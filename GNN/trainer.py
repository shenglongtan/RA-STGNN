import torch
import torch.optim as optim
import torch.nn.functional as nn_f

from typing import Tuple, Any, List
from tools import masked_mae, masked_mape, masked_rmse, masked_mse


class Trainer:
    """
    The model's trainer.
    """

    def __init__(
            self,
            model,
            horizon_size: int,
            scalers,
            device,
            ae_model=None,
            use_ae: bool = False,
            ae_beta: float = 0.2,
            ae_lambda: float = 0.5,
            cl: bool = True,
            cl_update_num: int = 2500,
            gd_clip: int = None,
            opt_lr: float = 1e-3,
            opt_wd: float = 1e-4
    ):
        """
        Class object initialization function.
        @param model: The training model.
        @param cl_update_num: How many train times to update predict step in curriculum learning.
        @param horizon_size: The time step of predict.
        @param scalers: The scalers used to scale the input data.
        @param device: The device to use.
        @param cl: Whether to do curriculum learning.
        @param gd_clip: Whether to perform gradient clipping.
                        Gradient clipping is primarily used to prevent the "exploding gradient" problem, which can occur
                        when the gradients during backpropagation become excessively large. This can lead to numerical
                        instability and make training difficult or impossible.
        @param opt_lr: The learning rate value of optimizer.
        @param opt_wd: The weight decay value of optimizer.
        """
        self.scalers = scalers
        self.model = model
        self.model.to(device)
        self.ae_model = ae_model
        self.use_ae = use_ae and (ae_model is not None)
        self.ae_beta = ae_beta
        self.ae_lambda = ae_lambda
        if self.ae_model is not None:
            self.ae_model.to(device)

        params = list(self.model.parameters())
        if self.use_ae:
            params += list(self.ae_model.parameters())
        self.optimizer = optim.Adam(params, lr=opt_lr, weight_decay=opt_wd)
        # self.loss = masked_mse  # The Loss function of using in train process.
        self.loss = masked_mae  # The Loss function of using in train process.
        # self.loss = torch.nn.HuberLoss(delta=0.01)  # The Loss function of using in train process.
        self.gd_clip = gd_clip
        self.train_num = 1  # The number of train times.
        self.pred_step = 1  # The number of predict step.
        self.horizon_size = horizon_size
        self.cl = cl
        self.cl_update_num = cl_update_num

    def train(
            self,
            input_x: torch.tensor,
            true_y: torch.tensor,
            sample_indices: torch.tensor = None
    ) -> tuple[list[Any], Any]:
        """
        Train the model.
        @param input_x: The feature matrix.
                        The shape of input_x: [batch_size, feature_num, len(node_id), window_size].
        @param true_y: The target matrix.
                       The shape of true_y: [batch_size, len(node_id), horizon_size].
        @param sample_indices: The index of each node in split sub graph.
        @return: Tuple[float, float, float]:
                    - loss (float): The calculated loss value.
                    - mape (float): The calculated Mean Absolute Percentage Error (MAPE).
                    - rmse (float): The calculated Root Mean Squared Error (RMSE).
        """
        self.model.train()
        if self.use_ae:
            self.ae_model.train()
        self.optimizer.zero_grad()
        # The shape of output_y is [batch_size, 1, node_num, horizon_size].
        pred_y, adj_m_save = self.model(input_x, sample_indices)

        # The shape of true_y:
        # [batch_size, len(node_id), window_size] → [batch_size, 1, len(node_id), window_size].
        true_y = torch.unsqueeze(true_y, dim=1)

        # 进行Loss计算
        if self.train_num % self.cl_update_num == 0 and self.pred_step <= self.horizon_size:
            self.pred_step += 1
        if self.cl:  # whether to do curriculum learning.
            loss = self.loss(pred_y[..., :self.pred_step], true_y[..., :self.pred_step])
        else:
            loss = self.loss(pred_y, true_y)

        if self.use_ae:
            # Only reconstruct target channel (channel 0).
            hist = input_x[:, 0:1, :, :]
            true_win = torch.cat([hist, true_y], dim=3)
            pred_win = torch.cat([hist, pred_y], dim=3)

            rec_true = self.ae_model(true_win)
            rec_pred = self.ae_model(pred_win)

            rec_loss_true = nn_f.mse_loss(rec_true, true_win)
            rec_loss_pred = nn_f.mse_loss(rec_pred, pred_win)
            loss = loss + self.ae_beta * (rec_loss_true + self.ae_lambda * rec_loss_pred)

        loss.backward()

        # Whether to perform gradient clipping.
        if self.gd_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gd_clip)

        self.optimizer.step()

        self.train_num += 1  # 训练次数+1

        return [
            loss.item(),
            masked_mape(pred_y, true_y).item(),
            masked_rmse(pred_y, true_y).item()
        ], adj_m_save

    def eval(self, input_x: torch.Tensor, true_y: torch.tensor) -> Tuple[float, float, float]:
        """
        Evaluate the model.
        @param input_x: The feature matrix.
                        The shape of input_x: [batch_size, feature_num, len(node_id), window_size].
        @param true_y: The target matrix.
                       The shape of true_y: [batch_size, len(node_id), window_size].
        @return: Tuple[float, float, float]:
                    - loss (float): The calculated loss value.
                    - mape (float): The calculated Mean Absolute Percentage Error (MAPE).
                    - rmse (float): The calculated Root Mean Squared Error (RMSE).
        """
        self.model.eval()
        output_y, _ = self.model(input_x)
        true_y = torch.unsqueeze(true_y, dim=1)

        loss = self.loss(output_y, true_y).item()

        if self.scalers is not None:  # 输入数据是经过标准化的
            pred_y = self.scalers.inverse_transform(output_y)
            true_y = self.scalers.inverse_transform(true_y)
        else:
            pred_y = output_y

        return (
            loss,
            masked_mape(pred_y, true_y).item(),
            masked_rmse(pred_y, true_y).item(),
        )


class Optim(object):

    def __init__(self, params, method, lr, clip, lr_decay=1, start_decay_at=None):
        self.params = params  # careful: params may be a generator
        self.last_ppl = None
        self.lr = lr
        self.gd_clip = clip
        self.method = method
        self.lr_decay = lr_decay
        self.start_decay_at = start_decay_at
        self.start_decay = False

        self._create_optimizer()

    def step(self):
        # Compute gradients norm.
        grad_norm = 0
        if self.gd_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.params, self.gd_clip)

        # for param in self.params:
        #     grad_norm += math.pow(param.grad.data.norm(), 2)
        #
        # grad_norm = math.sqrt(grad_norm)
        # if grad_norm > 0:
        #     shrinkage = self.max_grad_norm / grad_norm
        # else:
        #     shrinkage = 1.
        #
        # for param in self.params:
        #     if shrinkage < 1:
        #         param.grad.data.mul_(shrinkage)
        self.optimizer.step()
        return grad_norm

    def _create_optimizer(self):
        if self.method == 'sgd':
            self.optimizer = optim.SGD(self.params, lr=self.lr, weight_decay=self.lr_decay)
        elif self.method == 'adagrad':
            self.optimizer = optim.Adagrad(self.params, lr=self.lr, weight_decay=self.lr_decay)
        elif self.method == 'adadelta':
            self.optimizer = optim.Adadelta(self.params, lr=self.lr, weight_decay=self.lr_decay)
        elif self.method == 'adam':
            self.optimizer = optim.Adam(self.params, lr=self.lr, weight_decay=self.lr_decay)
        else:
            raise RuntimeError("Invalid optim method: " + self.method)

    # decay learning rate if val perf does not improve or we hit the start_decay_at limit
    def updateLearningRate(self, ppl, epoch):
        if self.start_decay_at is not None and epoch >= self.start_decay_at:
            self.start_decay = True
        if self.last_ppl is not None and ppl > self.last_ppl:
            self.start_decay = True

        if self.start_decay:
            self.lr = self.lr * self.lr_decay
            print("Decaying learning rate to %g" % self.lr)
        # only decay for one epoch
        self.start_decay = False

        self.last_ppl = ppl

        self._create_optimizer()

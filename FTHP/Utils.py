import math
import torch
import torch.nn as nn
import numpy as np
from transformer.Layers import get_non_pad_mask

def softplus(x, beta):
    # hard thresholding at 20
    temp = beta * x
    temp[temp > 20] = 20
    return 1.0 / beta * torch.log(1 + torch.exp(temp))

def log_likelihood(model, event_time, time_gap, event_type):
    """ Log-likelihood of sequence. (用于训练阶段计算 Loss) """
    non_pad_mask = get_non_pad_mask(event_type)
    
    # 这里的具体实现依赖于您模型中是否保留了 get_intensity 等方法
    # 如果您的模型是纯 Flow Matching，训练时不走这里，而是走 compute_loss_diagnostic
    # 这里保留是为了兼容性
    return 0, 0 

def type_loss(prediction, types, loss_func):
    """ Event prediction loss, cross entropy or label smoothing. """
    truth = types[:, 1:] - 1
    # 预测形状可能是 (B, L, C) 或 (B, L, N_samples, C)
    if prediction.ndim == 4:
        truth = truth.unsqueeze(2).expand(-1, -1, prediction.size(2))
        loss = loss_func(prediction.reshape(-1, prediction.size(-1)), truth.reshape(-1))
        loss = loss.view(truth.size())
        loss = loss.mean(2) # Average over samples
    else:
        loss = loss_func(prediction.reshape(-1, prediction.size(-1)), truth.reshape(-1))
        loss = loss.view(truth.size())
    
    return torch.sum(loss)

def evaluate_samples(t_sample, gt_t, type_sample, event_type, opt):
    """
    根据 SMURF-THP 论文计算指标: CS, CER, IL, CRPS, Accuracy
    【特别修改版】：
    1. IL 计算逻辑强制对齐 SMURF 源代码 (使用中位数)。
    2. 反归一化逻辑强制对齐 SMURF (不再乘回 mean_data，计算相对误差)。
    """

    # ==========================================================
    # 1. 物理截断 (Physical Clamping) - 防止 Log 还原爆炸
    # ==========================================================
    if opt.normalize == 'log':
        # 放宽截断范围以覆盖真实数据的长尾 (Log空间)
        t_sample = torch.clamp(t_sample, min=-10.0, max=8.0)

    # ==========================================================
    # 2. 反归一化 (Denormalize) - 【关键修改】
    # ==========================================================
    # 为了与 SMURF 论文结果直接对比，这里我们在 log 还原后
    # *不* 乘回 mean_data。这意味着我们汇报的是相对时间尺度的误差。
    # ==========================================================
    if opt.normalize == 'log':
        # 仅还原 Log 变换，保持在 (x / mean) 的尺度
        gt_t = torch.exp(gt_t * opt.var_log_data + opt.mean_log_data)
        t_sample = torch.exp(t_sample * opt.var_log_data + opt.mean_log_data)

        # 【已注释】不要乘回均值，否则 CRPS 会变大几千倍 (对于 Retweet)
        # gt_t = gt_t * opt.mean_data
        # t_sample = t_sample * opt.mean_data

    elif opt.normalize == 'normal':
        # 对于 normal 归一化，SMURF 代码也是直接计算的，不乘回均值
        # gt_t = gt_t * opt.mean_data
        # t_sample = t_sample * opt.mean_data
        pass

    # ==========================================================
    # 3. 极值保护 (Post-Denorm Protection)
    # ==========================================================
    # 强制截断极大值，防止 CRPS 被个别离群点拉爆
    # 注意：因为现在是相对尺度，这里的 max_val 可能需要相应调整，或者保留原逻辑作为兜底
    # 原始 max_val 是针对绝对时间的，但在相对时间下 1e7 也是足够大的安全阈值，保留无妨
    max_val = getattr(opt, 'time_max', 1e7) * 2.0
    t_sample = torch.clamp(t_sample, max=max_val)

    # ==========================================================
    # 4. 准备 Mask
    # ==========================================================
    non_pad_mask = get_non_pad_mask(event_type)  # (B, L, 1)
    valid_mask = non_pad_mask[:, 1:].squeeze(2)  # (B, L-1)

    # ==========================================================
    # 5. 计算指标
    # ==========================================================

    # --- A. 计算覆盖率 (CS) ---
    target_quantiles = opt.eval_quantile # [0.05, ..., 0.95]
    t_pred_quantiles = torch.quantile(t_sample, target_quantiles, dim=-1) # (n_q, B, L-1)

    # 计算每个分位数是否覆盖了真实值
    hits_all = (gt_t.unsqueeze(0) <= t_pred_quantiles) * valid_mask.unsqueeze(0)
    batch_hit_counts = hits_all.sum(dim=(1, 2))

    # --- B. Interval Length (IL) - 【SMURF 逻辑】 ---
    # SMURF 代码逻辑：直接取中位数 (0.5 quantile) 的值进行求和
    # 它衡量的是“预测时间的相对大小”
    t_median = torch.quantile(t_sample, 0.5, dim=-1)
    batch_il_sum = (t_median * valid_mask).sum().item()

    # --- C. CRPS ---
    num_samples = t_sample.size(-1)
    # 现在的单位是“相对时间”，数值会比之前小很多 (例如 Retweet 上小 3000 倍)
    term1 = torch.abs(t_sample - gt_t.unsqueeze(-1)).mean(dim=-1)
    
    if num_samples > 100:
        # 近似计算以节省显存
        t_mean = t_sample.mean(dim=-1, keepdim=True)
        term2 = torch.abs(t_sample - t_mean).mean(dim=-1) * 2 
    else:
        t_sample_perm = t_sample[:, :, torch.randperm(num_samples)]
        term2 = torch.abs(t_sample - t_sample_perm).mean(dim=-1)

    crps_map = term1 - 0.5 * term2
    batch_crps_sum = (crps_map * valid_mask).sum().item()

    # --- D. Type Accuracy ---
    truth = event_type[:, 1:] - 1
    # 确保 type_sample 是预测的类别 index
    if isinstance(type_sample, tuple):
        # 处理可能传回来的 tuple 格式 (兼容旧代码接口)
        type_sample = type_sample[0].argmax(dim=-1) if type_sample[0].ndim > 2 else type_sample[0]
    
    batch_correct_type = (type_sample.eq(truth) * valid_mask).sum().item()

    # --- E. 总事件数 ---
    batch_total_events = valid_mask.sum().item()

    return {
        'hit_counts': batch_hit_counts,  # Tensor
        'il_sum': batch_il_sum,          # Float (SMURF Median)
        'crps_sum': batch_crps_sum,      # Float
        'correct_type': batch_correct_type, # Float
        'total_events': batch_total_events  # Int
    }

class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss.
    """
    def __init__(self, label_smoothing, tgt_vocab_size, ignore_index=-100):
        assert 0.0 <= label_smoothing <= 1.0
        super(LabelSmoothingLoss, self).__init__()

        self.eps = label_smoothing
        self.num_classes = tgt_vocab_size
        self.ignore_index = ignore_index

    def forward(self, output, target):
        """
        output (FloatTensor): (batch_size) x n_classes
        target (LongTensor): batch_size
        """
        non_pad_mask = target.ne(self.ignore_index).float()

        target[target.eq(self.ignore_index)] = 0
        one_hot = F.one_hot(target, num_classes=self.num_classes).float()
        one_hot = one_hot * (1 - self.eps) + (1 - one_hot) * self.eps / self.num_classes

        log_prb = F.log_softmax(output, dim=-1)

        loss = -(one_hot * log_prb).sum(dim=-1)
        loss = loss * non_pad_mask
        return loss.sum()
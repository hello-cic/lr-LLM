#ifndef UW_HPP
#define UW_HPP

#include <algorithm>
#include "header.hpp"


inline double nyes(const std::vector<double>& p, const std::vector<double>& tv) {
	double sum = 0;
	size_t n = std::min(p.size(), tv.size());
	for (size_t i = 0; i < n; i++) {
		// 每个输出维度：预测完全正确为 +1，完全错误为 -1
		double d = 1.5 - 2.0 * std::abs(tv[i] - p[i]);
		sum += d;
	}
	return sum;
}

inline double mse(const std::vector<double>& p, const std::vector<double>& tv) {
	double sum = 0;
	size_t n = std::min(p.size(), tv.size());
	for (size_t i = 0; i < n; i++) {
		double d = tv[i] - p[i];
		sum += d * d;
	}
	return sum;
}

// 软裁剪：用 tanh 渐进逼近边界，消除硬截断导致的"弹墙"震荡
// 权重在 [-limit, limit] 内几乎不变，超出部分以 tanh 渐近线收敛
inline void clip_weights(initc& c, double limit) {
	for (auto& row : c.iw) for (auto& w : row) w = limit * std::tanh(w / limit);
	for (auto& row : c.hw) for (auto& w : row) w = limit * std::tanh(w / limit);
	for (auto& row : c.ow) for (auto& w : row) w = limit * std::tanh(w / limit);
	for (auto& b : c.b) b = limit * std::tanh(b / limit);
	for (auto& ob : c.ob) ob = limit * std::tanh(ob / limit);
}

inline void decay_weights(initc& c, double factor) {
	for (auto& row : c.iw) for (auto& w : row) w *= factor;
	for (auto& row : c.hw) for (auto& w : row) w *= factor;
	for (auto& row : c.ow) for (auto& w : row) w *= factor;
	for (auto& b : c.b) b *= factor;
	for (auto& ob : c.ob) ob *= factor;
}

inline void uw(initc& c,
	const std::vector<std::vector<double>>& input,
	const std::vector<std::vector<double>>& ha,
	const std::vector<std::vector<double>>& hp,
	const std::vector<double>& output,
	const std::vector<int>& neur, int step, const std::vector<double>& tv, int M, int N,
	double& lr, double progress = 0.0) {
	const size_t hidden = neur[1];
	const size_t feed = hidden - M;
	const size_t output_neurons = neur[2];
	const size_t input_neurons = neur[0];

	//打鸡血操作：乘性调整 + 上限封顶，避免绝对数值累加导致的过冲震荡
	// 训练后期 (progress>0.7) 抑制鸡血，避免在最优点附近因 mse 波动反复放大 lr 导致震荡
	double cur_mse = mse(output, tv);
	double base_lr = lr; // 记住进入 uw 时的基准 lr（已在外层做了衰减）
	if (progress < 0.7) {
		if (cur_mse > 2.5)      lr *= 1.5;
		else if (cur_mse > 1.0) lr *= 1.2;
		lr = std::min(lr, base_lr * 3.0); // 封顶 3 倍基准
	} else {
		// 后期：大幅削弱鸡血，仅极端情况微调，避免破坏精细收敛
		if (cur_mse > 3.0)      lr *= 1.08;
		else if (cur_mse > 1.5) lr *= 1.03;
		lr = std::min(lr, base_lr * 1.3); // 封顶 1.3 倍，严格限制后期波动
	}

	// 全局多巴胺强度，映射到 [0,1]，预测越好强度越高
	const double dim = static_cast<double>(std::min(output.size(), tv.size()));
	double yes = nyes(output, tv);
	double DA = (std::tanh(yes / dim) + 1.0) * 0.5;

	// 输出层局部误差方向
	std::vector<double> r(output_neurons, 0.0);
	for (size_t i = 0; i < output_neurons; i++) {
		double target = (i < tv.size()) ? tv[i] : 0.0;
		r[i] = target - output[i];
	}

	const size_t last_idx = static_cast<size_t>(step) - 1;
	const std::vector<double>& last_h = ha[last_idx];

	// 输出层权重与偏置更新
	for (size_t i = 0; i < output_neurons; i++) {
		for (size_t j = 0; j < feed; j++) {
			c.ow[i][j] += lr * DA * r[i] * last_h[j];
		}
		c.ob[i] += lr * DA * r[i];
	}

	// 将输出误差线性投影回隐藏层，作为隐藏层更新方向
	std::vector<double> hidden_reward(hidden, 0.0);
	for (size_t j = 0; j < feed; j++) {
		double sum = 0.0;
		for (size_t i = 0; i < output_neurons; i++) {
			sum += r[i] * c.ow[i][j];
		}
		hidden_reward[j] = sum;
	}
	// 递归单元：通过隐藏层权重矩阵反向传播奖励信号
	// 递归单元最终通过前馈单元影响输出，因此取前馈单元奖励的加权平均
	if (feed > 0 && hidden > feed) {
		double avg_ff_reward = 0.0;
		for (size_t j = 0; j < feed; j++) { avg_ff_reward += std::abs(hidden_reward[j]); }
		avg_ff_reward /= static_cast<double>(feed);
		for (size_t j = feed; j < hidden; j++) {
			double sum = 0.0;
			for (size_t k = 0; k < feed; k++) {
				sum += hidden_reward[k] * c.hw[k][j];
			}
			hidden_reward[j] = sum * 0.5 + avg_ff_reward * 0.3;
			// 裁剪递归单元奖励，防止权重震荡时的噪声放大
			hidden_reward[j] = std::max(-2.0, std::min(2.0, hidden_reward[j]));
		}
	}

	// 沿整个时间步累积更新输入层与隐藏层
	for (int t = 0; t < step; t++) {
		const size_t cur = static_cast<size_t>(t);
		const std::vector<double>& h = ha[cur];
		const std::vector<double>& inp = input[cur];

		// 输入层权重与偏置更新
		for (size_t i = 0; i < feed; i++) {
			double post_dir = hidden_reward[i] * (1.0 - h[i] * h[i]); // tanh 导数
			for (size_t j = 0; j < input_neurons && j < inp.size(); j++) {
				c.iw[i][j] += lr * DA * post_dir * inp[j];
			}
			c.b[i] += lr * DA * post_dir;
		}

		// 隐藏层权重与偏置更新
		if (t > 0) {
			const std::vector<double>& prev_h = ha[cur - 1];
			for (size_t i = 0; i < hidden; i++) {
				double post_dir = hidden_reward[i] * (1.0 - h[i] * h[i]);
				for (size_t j = 0; j < hidden; j++) {
					c.hw[i][j] += lr * DA * post_dir * prev_h[j];
				}
				// 前馈偏置已在输入层更新，此处仅更新递归部分偏置
				if (i >= feed) {
					c.b[i] += lr * DA * post_dir;
				}
			}
		}
		else {
			// t=0 无前一时刻隐藏状态，仅更新递归部分偏置
			for (size_t i = feed; i < hidden; i++) {
				double post_dir = hidden_reward[i] * (1.0 - h[i] * h[i]);
				c.b[i] += lr * DA * post_dir;
			}
		}
	}

	clip_weights(c, 3.0); // 软裁剪边界放宽至 ±3.0，配合 tanh 渐进收敛
}

#endif

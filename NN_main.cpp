#include <algorithm>
#define NOMINMAX
#include <Windows.h>
#include "init.hpp"
#include "run.hpp"
#include "uw.hpp"
#include "Softmax.hpp"

using std::cout;
using std::endl;
using std::vector;
using std::to_string;
using std::u32string;

static void ppb(int current, int total, int barWidth = 50) {
	if (total <= 0) return;

	float progress = static_cast<float>(current) / total;
	int filled = static_cast<int>(barWidth * progress);

	std::string bar = "[";
	for (int i = 0; i < barWidth; ++i) {
		if (i < filled) bar += "=";
		else if (i == filled) bar += ">";
		else bar += " ";
	}
	bar += "] ";

	int percent = static_cast<int>(progress * 100);
	if (percent < 10) bar += "  ";
	else if (percent < 100) bar += " ";
	bar += std::to_string(percent) + "% (";
	bar += std::to_string(current) + "/" + std::to_string(total) + ")";

	std::cout << "\r" << bar;

	if (current >= total) cout << std::endl;
	else cout << std::flush;
}

runc NN(const vector<vector<double>>& input, const vector<double>& tv, initc& c,
size_t _step_, int step, double& clr, const vector<int>& neur, u32string m,
int N, int M) {
	if (m == U"go") {
		vector<double> mrs;
		mrs.reserve(_step_);
		double lr = clr;
		double se = 0.0;
		cout << "\n";
		if constexpr (sfe) { cout << "开启要好模式后，无法显示进度条" << endl; }
		double im = 0;
		// 权重快照：跟踪历史最低 mse 对应的权重，训练结束时恢复到最佳状态
		initc best_c = c;
		double best_mse = 1e9;
		for (size_t i = 0; ; i++) {
			if constexpr (!sfe) if (i >= _step_) break;
			runc rc = run(c, input, neur, step, N, M, 0.05);
			if (!rc.error.empty()) return rc;
			vector<double> opsm = sp(rc.output);

			double progress = (double)i / (double)_step_;
			uw(c, input, rc.ha, rc.hp, opsm, neur, step, tv, M, N, lr, progress);

			double mr = mse(opsm, tv);
			if (i == 0) im = mr;
			mrs.push_back(mr);
			se += mr;

			// 权重快照：记录历史最低 mse
			if (mr < best_mse) {
				best_mse = mr;
				best_c.iw = c.iw; best_c.hw = c.hw; best_c.b = c.b;
				best_c.ow = c.ow; best_c.ob = c.ob;
			}

			// EMA 融合：鸡血 boost 部分延续到下一轮，避免"过冲→不动→过冲"锯齿
			// 后期使用更激进的衰减，快速将 lr 压低到精细收敛区间
			if (progress < 0.7) {
				double decayed_lr = clr / (1.0 + 0.0001 * (double)i);
				lr = lr * 0.6 + decayed_lr * 0.4;
			} else {
				double decayed_lr = clr / (1.0 + 0.0005 * (double)i);
				lr = lr * 0.3 + decayed_lr * 0.7;
			}
			if constexpr (lt) {
				if (_step_ >= 10 && (i % 100 == 0 || i == _step_ - 1)) {
					double yes = nyes(opsm, tv);
					cout << "[tmp-log]mse = " << mr << "\tyes = " << yes
						<< "\tDA = " << std::tanh(yes / std::min(opsm.size(), tv.size()))
						<< "\tstep = " << i << endl;
				}
			}
			else {
				if constexpr (!sfe) { ppb((int)i + 1, (int)_step_); }
			}
			if constexpr (ee) {
				if constexpr (sfe) {
					if (mr < tvm || mr <= im * 0.01) {
						cout << "\n[log]提前结束（第" << i << "次时，当前mse=" << mr << "，yes=" << nyes(opsm, tv) << "）" << endl;
						break;
					}
				}
				else {
					if ((i > 30 && mr < 0.25) || mr <= im * 0.01) {
						cout << "\n[log]提前结束（第" << i << "次时，当前mse=" << mr << "）" << endl;
						break;
					}
				}
			}
		}
		if constexpr (!ee) { cout << "\n"; }
		cout << "[log]本段平均mse结果= " << se / mrs.size();
		if constexpr (!ee) { cout << "，当前mse=" << mrs[mrs.size() - 1]; }
		cout << "\n";
		// 训练结束后，如果最佳 mse 低于最终 mse，恢复到历史最佳权重
		if (best_mse < mrs.back()) {
			c.iw = best_c.iw; c.hw = best_c.hw; c.b = best_c.b;
			c.ow = best_c.ow; c.ob = best_c.ob;
			cout << "[log]已恢复到历史最佳权重（最佳mse=" << best_mse << "，最终mse=" << mrs.back() << "）\n";
		}
		clr = lr;
	}
	else if (m == U"end") { cout << "结束......"; return runc(); }
	else { runc rc; rc.error.push_back(U"未知模式"); return rc; }
	return runc();
}

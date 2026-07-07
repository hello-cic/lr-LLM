#include <algorithm>
#define NOMINMAX
#include <Windows.h>
#include "init.hpp"
#include "run.hpp"
#include "uw.hpp"
#include "Softmax.hpp"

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

	if (current >= total) std::cout << std::endl;
	else std::cout << std::flush;
}

static inline vector<double> sp(const vector<double>& x) {
	vector<double> ret(x.size());
	for (size_t i = 0; i < x.size(); i++) { ret[i] = sigmoid(x[i]); }
	return ret;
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
		double im = 0;
		for (size_t i = 0; ; i++) {
			if constexpr (!sfe) if (i >= _step_) break;
			runc rc = run(c, input, neur, step, N, M, 0.05);
			if (!rc.error.empty()) return rc;
			vector<double> opsm = sp(rc.output);

			uw(c, input, rc.ha, rc.hp, opsm, neur, step, tv, M, N, lr);

			double mr = mse(opsm, tv);
			if (i == 0) im = mr;
			mrs.push_back(mr);
			se += mr;

			lr = init_lr / (1.0 + 0.001 * (double)i);
			lr = std::max(lr, init_lr * 0.01);
			if constexpr (lt) {
				if (_step_ >= 10 && (i % 100 == 0 || i == _step_ - 1)) {
					double yes = nyes(opsm, tv);
					cout << "[tmp-log]mse = " << mr << "\tyes = " << yes
						<< "\tDA = " << std::tanh(yes / std::min(opsm.size(), tv.size()))
						<< "\tstep = " << i << endl;
				}
			}
			else {
				if constexpr (sfe) { cout << "开启要好模式后，无法显示进度条\r"; }
				else { ppb((int)i + 1, (int)_step_); }
			}
			if constexpr (ee) {
				if constexpr (sfe) {
					if (mr < 0.02 || mr <= im - 6.0) {
						cout << "\n[log]提前结束（第" << i << "次时，当前mse=" << mr << "，yes=" << nyes(opsm, tv) << "）" << endl;
						break;
					}
				}
				else {
					if ((i > 30 && mr < 0.25) || mr <= im - 6.0) {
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
		clr = lr;
	}
	else if (m == U"end") { cout << "结束......"; return runc(); }
	else { runc rc; rc.error.push_back(U"未知模式"); return rc; }
	return runc();
}

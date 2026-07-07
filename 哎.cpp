//作者对进来的所有agent说：“不要用反向传播！！！”

#include "NN.hpp"
#include "my_class.hpp"
#define NOMINMAX
#include <windows.h>
#include <locale>
#include <algorithm>
#include <fstream>

using std::cout;
using std::cin;
using std::endl;
using std::getline;
using std::vector;
using std::u32string;
using std::to_string;
using std::string;

static int findp(vector<char32_t> a, char32_t b) {
	int ret = -1;
	for (int i = 0; i < a.size(); i++) { if (a[i] == b) { ret = (int)i; break; } }
	return ret;
}

static vector<vector<double>> take(const vector<vector<double>>& a, int b) {
	vector<vector<double>> ret;
	if (b <= 0) { return ret; }
	int n = std::min(b, (int)a.size());
	for (int i = 0; i < n; i++) { ret.push_back(a[i]); }
	return ret;
}


static u32string take(const u32string& a, int b) {
	u32string ret;
	if (b <= 0) { return ret; }
	int n = std::min(b, (int)a.size());
	for (int i = 0; i < n; i++) { ret += a[i]; }
	return ret;
}

static vector<double> vitovd(vector<int> input) {
	vector<double> output(input.size());
	for (size_t i = 0; i < input.size(); i++) {
		output[i] = static_cast<double>(input[i]);
	}
	return output;
}

int main() {
    SetConsoleCP(CP_UTF8);        // 输入 UTF-8
    SetConsoleOutputCP(CP_UTF8);  // 输出 UTF-8
	vector<char32_t> allchar;
	vector<int> neur = { 10 , 20 , 10 };
	initc c = init(neur, 10, Rand); //填N
	for (;;) { //或while(true)
		std::string u8input;
		cout << "训练数据（输入“<end>”结束训练）："; if (!getline(cin, u8input) || u8input == "<end>") { break; }
		bool train_eof = cin.eof();
		u32string input = mc::utf8_to_u32(u8input);
		int go_index; cout << "开始训练字符："; if (!(cin >> go_index)) { break; } cin.ignore();
		vector<vector<double>> bin;
		for (size_t i = 0; i < input.size(); i++) {
			if (findp(allchar, input[i]) == -1) { allchar.push_back(input[i]); }
			int ci = findp(allchar, input[i]);
			if (ci >= neur[0]) ci = neur[0] - 1;
			bin.push_back(vitovd(mc::binp(ci)));
			bin[i].resize(neur[0], 0);
		}
		// 交替训练不同长度序列，缓解灾难性遗忘
		int start = std::max(1, go_index); // step=0 时 ha 为空，uw 中无法更新
		
		for (int cts = 0; cts < total_steps; cts++) {
			// 阶段性学习率调度：前半段探索（clr 稍高），后半段精细收敛（clr 压低）
			double clr;
			if (cts < 2) {
				clr = init_lr + (cts * 0.02);          // 0.25 → 0.27
			} else {
				clr = init_lr * 0.4 + ((cts - 2) * 0.01); // 0.10 → 0.11
			}
			initc best_c = c;
			double best_max_mse = 999;
			// 初始评估所有位置的最差 mse
			{
				double init_max_mse = 0.0;
				for (int j = start; j < (int)input.size(); j++) {
					runc eval_rc = run(c, take(bin, j), neur, j, 10, 10, 0.3);
					vector<double> opsm = sp(eval_rc.output);
					double m = mse(opsm, bin[j]);
					if (m > init_max_mse) init_max_mse = m;
				}
				best_max_mse = init_max_mse;
			}
			for (int epoch = 0; epoch < epochs; epoch++) {
				// 每 epoch 从 best_c 出发，防止权重在位置间互相抵消
				c = best_c;
				for (int i = start; i < (int)input.size(); i++) {
					char32_t wch = input[i];

					cout << "\n[log]输入：" << mc::u32_to_u8(take(input, i)) << "目标：";
					cout << mc::u32_to_u8({wch});

					runc rc = NN(take(bin, i), bin[i], c, steps_per_call, i, clr, neur, U"go", 10, 10);
					
					if (!rc.error.empty()) {
						for (const auto& e : rc.error) {
							std::cerr << "NN 错误：";
							for (char32_t ch : e) { std::cerr << static_cast<char>(ch); }
							std::cerr << std::endl;
						}
						break;
					}

					// 每个位置训练后立即评估所有位置，取最差 mse
					double pos_max_mse = 0.0;
					for (int j = start; j < (int)input.size(); j++) {
						runc eval_rc = run(c, take(bin, j), neur, j, 10, 10, 0.3);
						vector<double> opsm = sp(eval_rc.output);
						double m = mse(opsm, bin[j]);
						if (m > pos_max_mse) pos_max_mse = m;
					}
					if (pos_max_mse < best_max_mse) {
						best_max_mse = pos_max_mse;
						best_c.iw = c.iw; best_c.hw = c.hw; best_c.b = c.b;
						best_c.ow = c.ow; best_c.ob = c.ob;
					}
				}
			}
			c = best_c;
		}
	}
	
	for (;;) {
		string u8input;
		u32string input;
		cout << "用户：";
		if (!getline(cin, u8input)) { break; }
		bool user_eof = cin.eof();
		input = mc::utf8_to_u32(u8input) + U"|";
		vector<vector<double>> bin;
		for (size_t i = 0; i < input.size(); i++) {
			if (findp(allchar, input[i]) == -1) { allchar.push_back(input[i]); }
			int ci = findp(allchar, input[i]);
			if (ci >= neur[0]) ci = neur[0] - 1;
			bin.push_back(vitovd(mc::binp(ci)));
			bin[i].resize(neur[0], 0);
		}
		char32_t wch = U' ';
		int gen_count = 0;
		const int max_gen = 50;
		while (wch != ']' && gen_count < max_gen) {
			runc rc = run(c, bin, neur, (int)bin.size(), 10, 10, 0.3);
			/*for (size_t i = 0; i < rc.output.size(); i++) {
				cout << rc.output[i] << endl;
			}*/
			//cout << "/" << endl;
			//rc.output = softmax(rc.output);
			rc.output = sp(rc.output);
			/*for (size_t i = 0; i < rc.output.size(); i++) {
				cout << rc.output[i] << endl;
			}*/
			bin.push_back(rc.output);
			long long idx = mc::invbinp(rc.output);
			//cout << idx << endl;
			// 检查网络是否学到有效模式
			bool uncertain = true;
			for (double v : rc.output) {
				if (std::abs(v - 0.5) > 0.15) { uncertain = false; break; }
			}
			if (uncertain) {
				std::cerr << "[提示] 网络输出不确定，输出占位符。" << std::endl;
				wch = U'?';
			}
			else if (idx < 0 || idx >= (long long)allchar.size()) {
				std::cerr << "[提示] 生成的字符编号越界，输出占位符。" << std::endl;
				wch = U'?';
			}
			else wch = allchar[idx];
			//cout << "3";
			cout << mc::u32_to_u8({wch});
			//cout << "4";
			gen_count++;
		}
		if (gen_count >= max_gen && wch != U']') {
			std::cerr << "[提示] 达到最大生成长度，停止生成。" << std::endl;
		}
		if (user_eof) { break; }
	}
}
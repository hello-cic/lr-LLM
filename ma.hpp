#ifndef MA_HPP
#define MA_HPP

#include "header.hpp"
#include "my_class.hpp"
//<wchar.h>已经被间接引入了

const float ZP = UserZP / 100.0f;


char32_t assistive(const vector<char32_t>& allchar, const std::vector<double>& nnop) {
	const size_t size = allchar.size();
	if (size == 0) return U'?';
	std::vector<std::vector<double>> charbin(size); //每个字符的编号
	for (size_t i = 0; i < size; i++) { charbin[i] = mc::vitovd(mc::binp(static_cast<int>(i))); }

	std::vector<double> charsim(size); //每个字符的相似度（点积）
	for (size_t i = 0; i < size; i++) {
		double sum = 0.0;
		for (size_t n = 0; n < nnop.size() && n < charbin[i].size(); n++) { sum += charbin[i][n] * nnop[n]; }
		charsim[i] = sum;
	}

	//{值, 原始索引}
	std::vector<std::pair<double, int>> indexed;
	for (size_t i = 0; i < charsim.size(); ++i) {
		indexed.emplace_back(charsim[i], static_cast<int>(i));
	}

	//按值降序排序
	std::sort(indexed.begin(), indexed.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

	//生成index
	std::mt19937 rng(std::random_device{}());
	//std::cout << "[tmp-log]ZP=" << ZP << std::endl;
	zigc gen(rng, ZP);
	int index = gen();
	if (index >= (int)indexed.size()) index = (int)indexed.size() - 1;
	if (index < 0) index = 0;

	auto& top = indexed[index];

	double val = top.first;
	int idx = top.second;
	char32_t output = allchar[idx];
	if constexpr (sl == true) {
		std::cout << "使用的参数是第" << index << "名像RNN输出的，TA的相似度是" << val << "，TA是";
		std::wcout << (wchar_t)output << std::endl;
	}
	return output;
}

#endif
#ifndef SOFTMAX_HPP
#define SOFTMAX_HPP

#include <vector>
#include <cmath>
#include <algorithm>

inline std::vector<double> softmax(const std::vector<double>& ip) {
	std::vector<double> op(ip.size());
	double max_val = *std::max_element(ip.begin(), ip.end());
	double sum = 0.0;
	for (size_t i = 0; i < ip.size(); i++) {
		double e = std::exp(ip[i] - max_val);
		op[i] = e;
		sum += e;
	}
	for (size_t i = 0; i < ip.size(); i++) {
		op[i] /= sum;
	}
	return op;
}

#endif

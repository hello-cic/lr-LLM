#ifndef YP_HPP
#define YP_HPP

#include <vector>
using std::vector;
#include <cmath>
using std::sqrt;

inline vector<double> jp(const vector<double>& a, const vector<double>& b) {
	vector<double> h;
	h.reserve(a.size());
	for (size_t i = 0; i < a.size(); i++) { h.push_back(a[i] * b[i]); }
	return h;
}
inline vector<double> jpp(const double a, const vector<double>& b) {
	vector<double> h;
	h.reserve(b.size());
	for (size_t i = 0; i < b.size(); i++) { h.push_back(a * b[i]); }
	return h;
}

inline double softads(double x, double eps = 0.1) { return sqrt(x * x + eps); }

#endif

#include <algorithm>
#define NOMINMAX
#include <Windows.h>
#include <gdiplus.h>
#include <vector>
#include <thread>
#include <mutex>
#include <cmath>
#include <string>
#include <sstream>
#include <iomanip>
#include "init.hpp"
#include "run.hpp"
#include "uw.hpp"
#include "Softmax.hpp"

#pragma comment(lib, "gdiplus.lib")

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
		if constexpr (ol) cout << "\n";
		if constexpr (sfe) { cout << "开启要好模式后，无法显示进度条" << endl; }
		double im = 0;
		runc rc;
		double mr = 0.0;

		double best_mse = 1e9;
		for (size_t i = 0; ; i++) {
			if constexpr (!sfe) if (i >= _step_) break;

			// 每次迭代重新计算前向传播，确保 uw() 使用当前权重的真实误差信号
			rc = run(c, input, neur, step, N, M, trr);
			if (!rc.error.empty()) return rc;
			vector<double> opsm = sp(rc.output);

			double progress = (double)i / (double)_step_;
			uw(c, input, rc.ha, rc.hp, opsm, neur, step, tv, M, N, lr, progress);

			mr = mse(opsm, tv);
			
			if (i == 0) im = mr;
			mrs.push_back(mr);
			se += mr;


			// EMA 融合：鸡血 boost 部分延续到下一轮，避免"过冲→不动→过冲"锯齿
			// 后期使用更激进的衰减，快速将 lr 压低到精细收敛区间
			if (progress < 0.7) {
				double decayed_lr = clr / (1.0 + 0.0001 * (double)i);
				lr = lr * 0.6 + decayed_lr * 0.4;
			}
			else {
				double decayed_lr = clr / (1.0 + 0.0002 * (double)i);
				lr = lr * 0.6 + decayed_lr * 0.4;
			}
			if constexpr (lt && ol) {
				if (_step_ >= 10 && (i % 100 == 0 || i == _step_ - 1)) {
					double yes = nyes(opsm, tv);
					cout << "[tmp-log]mse = " << mr << "\tyes = " << yes
						<< "\tDA = " << std::tanh(yes / std::min(opsm.size(), tv.size()))
						<< "\tstep = " << i << endl;
				}
			}
			else {
				if constexpr ((!sfe) && ol) { ppb((int)i + 1, (int)_step_); }
			}
			if constexpr (ee) {
				if constexpr (sfe) {
					if (mr < tvm || mr <= im * 0.01) {
						if constexpr (ol) cout << "\n[log]提前结束（第" << i << "次时，当前mse=" << mr << "，yes=" << nyes(opsm, tv) << "）" << endl;
						break;
					}
				}
				else {
					if ((i > 30 && mr < 0.25) || mr <= im * 0.01) {
						if constexpr (ol) cout << "\n[log]提前结束（第" << i << "次时，当前mse=" << mr << "）" << endl;
						break;
					}
				}

			}
		}
		if constexpr (ol) {
			if constexpr (!ee) { cout << "\n"; }
			cout << "[log]本段平均mse结果= " << se / mrs.size();
			if constexpr ((!ee)) { cout << "，当前mse=" << mrs[mrs.size() - 1]; }
			cout << "\n";
		}
		
		clr = lr;

		rc.zhmr = mr;
		return rc;
	}
	else if (m == U"end") { runc rc; cout << "结束......"; return rc; }
	else { runc rc; rc.error.push_back(U"未知模式"); return rc; }
	return runc();
}

// ══════════════════════════════════════════════════
// Loss Window — 独立窗口实时显示 MSE 损失函数折线图
// ══════════════════════════════════════════════════
namespace loss_window {

static std::vector<double>  g_data;
static std::mutex           g_mutex;
static std::thread          g_thread;
static HWND                 g_hwnd = nullptr;
static bool                 g_running = false;
static ULONG_PTR            g_gdiToken = 0;
static Gdiplus::Bitmap*     g_backBuf = nullptr;
static int                  g_hoverIdx = -1;
static const int            g_maxPoints = 200;
static int                  g_width = 600;
static int                  g_height = 400;
static const wchar_t*       g_title = L"Loss Function";

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE:
        return 0;
    case WM_SIZE: {
        RECT rc; GetClientRect(hwnd, &rc);
        g_width = rc.right; g_height = rc.bottom;
        if (g_backBuf) delete g_backBuf;
        g_backBuf = new Gdiplus::Bitmap(g_width, g_height, PixelFormat32bppARGB);
        InvalidateRect(hwnd, nullptr, FALSE);
        return 0;
    }
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc; GetClientRect(hwnd, &rc);

        if (!g_backBuf || g_backBuf->GetWidth() != rc.right || g_backBuf->GetHeight() != rc.bottom) {
            if (g_backBuf) delete g_backBuf;
            g_backBuf = new Gdiplus::Bitmap(rc.right, rc.bottom, PixelFormat32bppARGB);
        }
        Gdiplus::Graphics gfxBuf(g_backBuf);
        gfxBuf.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);

        Gdiplus::SolidBrush bgBrush(Gdiplus::Color(30, 30, 30));
        gfxBuf.FillRectangle(&bgBrush, 0, 0, rc.right, rc.bottom);

        Gdiplus::Pen gridPen(Gdiplus::Color(60, 60, 60), 1.0f);
        int padL = 60, padR = 30, padT = 20, padB = 40;
        int plotW = rc.right - padL - padR;
        int plotH = rc.bottom - padT - padB;

        for (int i = 0; i <= 4; i++) {
            int y = padT + (plotH * i) / 4;
            gfxBuf.DrawLine(&gridPen, padL, y, padL + plotW, y);
        }
        for (int i = 0; i <= 4; i++) {
            int x = padL + (plotW * i) / 4;
            gfxBuf.DrawLine(&gridPen, x, padT, x, padT + plotH);
        }

        std::vector<double> data;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            data = g_data;
        }

        Gdiplus::Font axisFont(L"Consolas", 9);
        Gdiplus::SolidBrush textBrush(Gdiplus::Color(180, 180, 180));
        Gdiplus::StringFormat fmtRight, fmtCenter;
        fmtRight.SetAlignment(Gdiplus::StringAlignmentFar);
        fmtRight.SetLineAlignment(Gdiplus::StringAlignmentCenter);
        fmtCenter.SetAlignment(Gdiplus::StringAlignmentCenter);

        if (data.size() < 2) {
            fmtCenter.SetLineAlignment(Gdiplus::StringAlignmentCenter);
            std::wstring hint = (data.empty() ? L"Waiting for data..." : L"Collecting data (1 point)...");
            Gdiplus::RectF hintRect(0.0f, 0.0f, (float)rc.right, (float)rc.bottom);
            gfxBuf.DrawString(hint.c_str(), -1, &axisFont, hintRect, &fmtCenter, &textBrush);

            Gdiplus::Graphics gfxScreen(hdc);
            gfxScreen.DrawImage(g_backBuf, 0, 0);
            EndPaint(hwnd, &ps);
            return 0;
        }

        double yMin = 1e9, yMax = -1e9;
        for (double v : data) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }
        if (yMax - yMin < 0.001) yMax = yMin + 0.001;
        double yRange = yMax - yMin;
        yMin -= yRange * 0.1;
        yMax += yRange * 0.1;
        yRange = yMax - yMin;

        for (int i = 0; i <= 4; i++) {
            double val = yMax - (yRange * i) / 4.0;
            std::wostringstream oss;
            oss << std::fixed << std::setprecision(4) << val;
            Gdiplus::RectF labelRect(0.0f, (float)(padT + (plotH * i) / 4 - 8), (float)(padL - 8), 16.0f);
            gfxBuf.DrawString(oss.str().c_str(), -1, &axisFont, labelRect, &fmtRight, &textBrush);
        }

        std::wstring yLabel = L"MSE";
        Gdiplus::RectF yLabelRect(8.0f, 0.0f, 20.0f, (float)padT);
        gfxBuf.DrawString(yLabel.c_str(), -1, &axisFont, yLabelRect, &fmtCenter, &textBrush);

        if (!data.empty()) {
            std::wostringstream xoss;
            xoss << (int)data.size();
            Gdiplus::RectF xLabelRect((float)(padL + plotW - 30), (float)(rc.bottom - padB + 4), 60.0f, 16.0f);
            gfxBuf.DrawString(xoss.str().c_str(), -1, &axisFont, xLabelRect, &fmtCenter, &textBrush);
        }

        float dx = (float)plotW / std::max((int)data.size() - 1, 1);
        Gdiplus::Pen linePen(Gdiplus::Color(80, 200, 255), 2.0f);
        Gdiplus::Pen glowPen(Gdiplus::Color(40, 100, 180), 4.0f);
        glowPen.SetStartCap(Gdiplus::LineCapRound); glowPen.SetEndCap(Gdiplus::LineCapRound);
        linePen.SetStartCap(Gdiplus::LineCapRound); linePen.SetEndCap(Gdiplus::LineCapRound);

        std::vector<Gdiplus::PointF> pts;
        for (int i = 0; i < (int)data.size(); i++) {
            float x = (float)padL + dx * i;
            float y = (float)(padT + plotH - (plotH * (data[i] - yMin) / yRange));
            pts.push_back(Gdiplus::PointF(x, y));
        }
        if (pts.size() >= 2) {
            gfxBuf.DrawLines(&glowPen, pts.data(), (int)pts.size());
            gfxBuf.DrawLines(&linePen, pts.data(), (int)pts.size());
        }

        Gdiplus::SolidBrush ptBrush(Gdiplus::Color(255, 255, 255));
        int step = std::max(1, (int)data.size() / 100);
        for (int i = 0; i < (int)data.size(); i += step)
            gfxBuf.FillEllipse(&ptBrush, pts[i].X - 2.0f, pts[i].Y - 2.0f, 4.0f, 4.0f);
        if (!pts.empty()) {
            Gdiplus::SolidBrush lastBrush(Gdiplus::Color(255, 80, 80));
            gfxBuf.FillEllipse(&lastBrush, pts.back().X - 3.0f, pts.back().Y - 3.0f, 6.0f, 6.0f);
        }

        if (g_hoverIdx >= 0 && g_hoverIdx < (int)data.size()) {
            float hx = pts[g_hoverIdx].X, hy = pts[g_hoverIdx].Y;
            Gdiplus::Pen hPen(Gdiplus::Color(255, 255, 100), 1.0f);
            gfxBuf.DrawLine(&hPen, hx, (float)padT, hx, (float)(padT + plotH));

            std::wostringstream hoss;
            hoss << L"step " << g_hoverIdx << L": " << std::fixed << std::setprecision(6) << data[g_hoverIdx];
            Gdiplus::SolidBrush hbg(Gdiplus::Color(220, 40, 40, 40));
            Gdiplus::SolidBrush hText(Gdiplus::Color(255, 255, 255));
            float tw = 240.0f, tipX = hx + 10, tipY = hy - 20;
            if (tipX + tw > rc.right) tipX = hx - tw - 10;
            if (tipY < 0) tipY = 0;
            Gdiplus::RectF tipRect(tipX, tipY, tw, 18.0f);
            gfxBuf.FillRectangle(&hbg, tipRect);
            gfxBuf.DrawString(hoss.str().c_str(), -1, &axisFont,
                Gdiplus::RectF(tipX + 4, tipY + 1, tw - 8, 16.0f), &fmtRight, &hText);
        }

        Gdiplus::Graphics gfxScreen(hdc);
        gfxScreen.DrawImage(g_backBuf, 0, 0);
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_MOUSEMOVE: {
        int mx = LOWORD(lp), my = HIWORD(lp);
        int padL = 60, padT = 20, padB = 40;
        RECT rc; GetClientRect(hwnd, &rc);
        int plotW = rc.right - padL - 30;
        int plotH = rc.bottom - padT - padB;

        std::vector<double> data;
        { std::lock_guard<std::mutex> lock(g_mutex); data = g_data; }
        if (data.size() >= 2 && mx >= padL && mx <= padL + plotW && my >= padT && my <= padT + plotH) {
            float dx = (float)plotW / ((int)data.size() - 1);
            int idx = (int)((mx - padL) / dx + 0.5f);
            if (idx < 0) idx = 0;
            if (idx >= (int)data.size()) idx = (int)data.size() - 1;
            if (idx != g_hoverIdx) { g_hoverIdx = idx; InvalidateRect(hwnd, nullptr, FALSE); }
        } else {
            if (g_hoverIdx != -1) { g_hoverIdx = -1; InvalidateRect(hwnd, nullptr, FALSE); }
        }
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProc(hwnd, msg, wp, lp);
}

static void WindowThread() {
    Gdiplus::GdiplusStartupInput gdiInput;
    Gdiplus::GdiplusStartup(&g_gdiToken, &gdiInput, nullptr);

    const wchar_t* className = L"LossWindowClass";
    WNDCLASSW wc = {};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandle(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = className;
    RegisterClassW(&wc);

    g_hwnd = CreateWindowExW(0, className, g_title, WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, g_width, g_height,
        nullptr, nullptr, GetModuleHandle(nullptr), nullptr);
    if (!g_hwnd) { Gdiplus::GdiplusShutdown(g_gdiToken); return; }

    ShowWindow(g_hwnd, SW_SHOW);
    UpdateWindow(g_hwnd);
    SetTimer(g_hwnd, 1, 33, nullptr);

    MSG msg;
    while (g_running && GetMessage(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }

    if (g_hwnd) { KillTimer(g_hwnd, 1); DestroyWindow(g_hwnd); g_hwnd = nullptr; }
    UnregisterClassW(className, GetModuleHandle(nullptr));
    if (g_backBuf) { delete g_backBuf; g_backBuf = nullptr; }
    Gdiplus::GdiplusShutdown(g_gdiToken);
}

void Init(const wchar_t* title) {
    if (g_running) return;
    g_title = title ? title : L"Loss Function";
    g_running = true;
    g_data.clear();
    g_thread = std::thread(WindowThread);
    for (int i = 0; i < 50 && g_hwnd == nullptr; i++) Sleep(50);
}

void AddPoint(double mse) {
    if (!g_running) return;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_data.push_back(mse);
        if ((int)g_data.size() > g_maxPoints)
            g_data.erase(g_data.begin(), g_data.end() - g_maxPoints);
    }
    if (g_hwnd) PostMessage(g_hwnd, WM_TIMER, 1, 0);
}

void Shutdown() {
    if (!g_running) return;
    g_running = false;
    if (g_hwnd) PostMessage(g_hwnd, WM_CLOSE, 0, 0);
    if (g_thread.joinable()) g_thread.join();
}

} // namespace loss_window

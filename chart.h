// chart.h — 网络速率折线图静态库 API
// 主程序通过此头文件调用 lib 绘制一帧折线图
#pragma once

#include <windows.h>
#include <ctime>

#ifdef __cplusplus
extern "C" {
#endif

// 单个数据点
typedef struct
{
    time_t timestamp;   // Unix 时间戳
    double upload;      // 上传速率 (B/s)
    double download;    // 下载速率 (B/s)
} NetDataPoint;

// 初始化：内部启动 GDI+、分配资源。主程序启动时调用一次。
void Chart_Init();

// 反初始化：释放资源。主程序退出时调用一次。
void Chart_Shutdown();

// 配置最大数据点数量（默认 60）。主程序初始化时调用。
void Chart_SetMaxPoints(int maxPoints);

// 清空所有数据
void Chart_Clear();

// 添加一个数据点（超出最大值时自动丢弃最旧的）
void Chart_AddPoint(time_t timestamp, double upload, double download);

// 获取当前数据点数量
int Chart_GetPointCount();

// 获取第 idx 个数据点（0-based），idx 越界返回 NULL
const NetDataPoint* Chart_GetPoint(int idx);

// 核心：绘制一帧到指定 HDC 的 rect 区域内
// hoverIdx: 鼠标悬停的数据点索引，-1 表示无悬停
void Chart_DrawFrame(HDC hdc, const RECT* rect, int hoverIdx);

// 坐标→数据点索引。给定鼠标 X 坐标（客户区坐标）和绘图区域
int Chart_HitTest(int mouseX, const RECT* rect);

#ifdef __cplusplus
}
#endif

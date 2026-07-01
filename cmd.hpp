#ifndef cmd_h
#define cmd_h

//常数
constexpr double init_lr = 0.1;
constexpr double PI = 3.1415926535;
//训练时
constexpr bool sfe = false; //要好模式：建议不动（true：忽略步数，到达目标后结束、false：达到步数后结束）
constexpr bool lt = false; //训练时打印：（true：tmp-log、false：进度条）
constexpr bool ee = false; //提前结束：（true：是的，启用提前结束、false：不，禁用提前结束）
//运行时
//（无）

#endif
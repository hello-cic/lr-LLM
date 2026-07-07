#ifndef CMD_HPP
#define CMD_HPP

//常数
constexpr double init_lr = 0.25;
constexpr double PI = 3.1415926535;
constexpr double Rand = 0.2;
constexpr double Benchmark = 0.0;
//训练时
constexpr bool sfe = false; //要好模式：建议不动（true：忽略步数，到达目标后结束、false：达到步数后结束）
constexpr bool lt = false; //训练时打印：（true：tmp-log、false：进度条）
constexpr bool ee = false; //提前结束：（true：是的，启用提前结束、false：不，禁用提前结束）
constexpr int epochs = 200;
constexpr int steps_per_call = 100;
constexpr int total_steps = 4;
constexpr double tvm = 0.002;
//运行时
//（无）

#endif
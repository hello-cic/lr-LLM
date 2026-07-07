#include "crow.h"
#include <iostream>

int main() {
    crow::SimpleApp app;

    // 测试路由
    CROW_ROUTE(app, "/")([]() {
        return "<h1>Hello from C++ Crow!</h1>";
        });

    // JSON API
    CROW_ROUTE(app, "/api/data")
        .methods("GET"_method)([]() {
        crow::json::wvalue x;
        x["message"] = "来自 C++ 后端的数据";
        x["status"] = 200;
        return crow::response(x);
            });

    // 接收前端 POST
    CROW_ROUTE(app, "/api/submit")
        .methods("POST"_method)([](const crow::request& req) {
        auto body = crow::json::load(req.body);
        if (!body) return crow::response(400, "Invalid JSON");

        crow::json::wvalue res;
        res["reply"] = "收到: " + std::string(body["name"].s());
        return crow::response(res);
            });

    std::cout << "Server running on http://localhost:18080\n";
    app.port(18080).multithreaded().run();
}
#ifndef MY_CLASS_HPP
#define MY_CLASS_HPP

#include <string>
using std::string;
using std::u32string;

#include <algorithm>
using std::find;

#include <vector>

#include <iostream>

class mc {
public:
    static u32string utf8_to_u32(const string& s) {
        std::u32string out;
        for (size_t i = 0; i < s.size(); ) {
            unsigned char c = s[i];
            char32_t cp = 0;
            int len = 0;

            if ((c & 0x80) == 0) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
            else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
            else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
            else { out += U'?'; ++i; continue; }

            if (i + len > s.size()) { out += U'?'; break; }

            for (int j = 1; j < len; ++j) {
                unsigned char n = s[i + j];
                if ((n & 0xC0) != 0x80) { cp = U'?'; break; }
                cp = (cp << 6) | (n & 0x3F);
            }
            out += cp;
            i += len;
        }
        return out;
    }
    
    static string u32_to_u8(const u32string& u32str) {
        string u8str;
        for (char32_t cp : u32str) {
            if (cp <= 0x7F) {
                u8str += static_cast<char>(cp);
            }
            else if (cp <= 0x7FF) {
                u8str += static_cast<char>(0xC0 | ((cp >> 6) & 0x1F));
                u8str += static_cast<char>(0x80 | (cp & 0x3F));
            }
            else if (cp <= 0xFFFF) {
                u8str += static_cast<char>(0xE0 | ((cp >> 12) & 0x0F));
                u8str += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                u8str += static_cast<char>(0x80 | (cp & 0x3F));
            }
            else if (cp <= 0x10FFFF) {
                u8str += static_cast<char>(0xF0 | ((cp >> 18) & 0x07));
                u8str += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                u8str += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                u8str += static_cast<char>(0x80 | (cp & 0x3F));
            }
        }
        return u8str;
    }

    static std::vector<int> bin(int input) {
        std::vector<int> result;
        if (input == 0) {
            result.push_back(0);
            return result;
        }
        while (input > 0) {
            result.push_back(input % 2);
            input /= 2;
        }
        std::reverse(result.begin(), result.end());
        return result;
    }

    static std::vector<int> binp(int input) {
        if (input < 0) return {1};
        std::vector<int> retval(input + 1, 0);
        retval[input] = 1;
        return retval;
    }


    static long long invbin(const std::vector<double>& bits) {
        long long decimal = 0;
        for (double bit : bits) {
            int b = (bit > 0.5) ? 1 : 0;
            //std::cout << b << std::endl;
            decimal = (decimal << 1) | b;
        }

        return decimal;
    }

    static long long invbinp(const std::vector<double>& bits) {
        if (bits.empty()) return -1;
        auto it = std::max_element(bits.begin(), bits.end());
        if (*it < 0.5) return -1;
        return static_cast<long long>(it - bits.begin());
    }
};

#endif

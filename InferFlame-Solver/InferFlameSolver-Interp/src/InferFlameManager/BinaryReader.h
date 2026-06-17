// BinaryReader.h
#pragma once
#include <vector>
#include <string>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <type_traits>

class BinaryReader {
public:
    static int32_t readInt32BE(std::ifstream& file) {
        int32_t value;
        file.read(reinterpret_cast<char*>(&value), 4);
        #if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            value = __builtin_bswap32(value);
        #endif
        return value;
    }

    static double readDoubleBE(std::ifstream& file) {
        uint64_t raw_value;
        file.read(reinterpret_cast<char*>(&raw_value), 8);
        
        #if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            raw_value = __builtin_bswap64(raw_value);
        #elif __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        #else
            #error "Unknown byte order"
        #endif
        
        double value;
        memcpy(&value, &raw_value, sizeof(double));
        return value;
    }

    template<typename T>
    static std::vector<T> readArray(std::ifstream& file) {
        int32_t length = readInt32BE(file);
        std::vector<T> result;
        result.reserve(length);

        if constexpr (std::is_same_v<T, std::string>) {
            for (int32_t i = 0; i < length; ++i) {
                int32_t strLen = readInt32BE(file);
                std::vector<char> buffer(strLen + 1, 0);
                file.read(buffer.data(), strLen);
                result.emplace_back(buffer.data());
            }
        } else if constexpr (std::is_same_v<T, int>) {
            for (int32_t i = 0; i < length; ++i) {
                result.push_back(readInt32BE(file));
            }
        } else if constexpr (std::is_same_v<T, double>) {
            for (int32_t i = 0; i < length; ++i) {
                result.push_back(readDoubleBE(file));
            }
        } else {
            static_assert(sizeof(T) == 0, "Unsupported type");
        }

        return result;
    }
};
// Compare normalized UTF-8 lines by exact 8-word windows and character 5-grams.
// Each output row corresponds to one query. No reference text is output.
#include <algorithm>
#include <codecvt>
#include <fstream>
#include <iostream>
#include <locale>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using U = std::u32string;
std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> utf;
std::unordered_set<U> grams(const std::string &line) {
    auto s = utf.from_bytes(line);
    std::unordered_set<U> keys;
    for (size_t i=0; i+5 <= s.size(); ++i) keys.insert(s.substr(i,5));
    return keys;
}
template<class Fn> void windows(const std::string &s, Fn visit) {
    std::vector<size_t> starts = {0};
    for (size_t i=0; i<s.size(); ++i) if (s[i]==' ') starts.push_back(i+1);
    starts.push_back(s.size()+1);
    for (size_t i=8; i<starts.size(); ++i)
        visit(s.substr(starts[i-8],starts[i]-1-starts[i-8]));
}
int main(int argc, char **argv) {
    if (argc!=3) return 1;
    std::ifstream candidates(argv[1]), refs(argv[2]);
    if (!candidates || !refs) return 2;
    std::unordered_map<U,std::vector<int>> index;
    std::unordered_map<std::string,std::vector<int>> phrases;
    std::vector<int> sizes;
    std::string s;
    while (std::getline(candidates,s)) {
        auto keys=grams(s);
        if (keys.empty()) return 3;
        for (auto &k:keys) index[k].push_back(sizes.size());
        windows(s,[&](const auto &w){phrases[w].push_back(sizes.size());});
        sizes.push_back(keys.size());
    }
    std::vector<int> matches(sizes.size()), hits(sizes.size());
    std::vector<double> peak(sizes.size());
    int n=0;
    while (std::getline(refs,s)) {
        ++n;
        windows(s,[&](const auto &w){
            auto it=phrases.find(w);
            if(it!=phrases.end()) for(int i:it->second) ++matches[i];
        });
        if (utf.from_bytes(s).size()<40) continue;
        auto keys=grams(s);
        std::fill(hits.begin(),hits.end(),0);
        for(auto &k:keys) {
            auto it=index.find(k);
            if(it!=index.end()) for(int i:it->second) ++hits[i];
        }
        for(size_t i=0;i<sizes.size();++i)
            peak[i]=std::max(peak[i],hits[i]/double(std::min<int>(sizes[i],keys.size())));
    }
    if (!refs.eof() || !candidates.eof() || !n) return 4;
    for(size_t i=0;i<sizes.size();++i) std::cout << matches[i] << " " << peak[i] << "\n";
}

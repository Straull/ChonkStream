// api.cpp — see api.h for the behaviour contract.
#include "api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <thread>

#include "../load/json.h"
#include "../vision/img_decode.h"
#include "backup.h"
#include "guard.h"
#include "freshness.h"
#include "hooks.h"
#include "privacy.h"
#include "reading.h"
#include "sessions.h"      // messages_json
#include "store.h"

namespace nc {

using Clock = std::chrono::steady_clock;
typedef unsigned char uchar;

// ================================================================================================ UTF-8
// Classifies the sequence starting at p (n >= 1 bytes available):
//   > 0 : a complete valid sequence of that many bytes
//   = 0 : a valid but incomplete prefix of a sequence (needs more bytes)
//   < 0 : invalid; *bad = length of the maximal subpart to replace by one U+FFFD (>= 1)
static int utf8_seq(const uchar* p, size_t n, size_t* bad) {
    uchar c = p[0];
    if (c < 0x80) return 1;
    int len;
    uchar lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c == 0xE0) { len = 3; lo = 0xA0; }
    else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) len = 3;
    else if (c == 0xED) { len = 3; hi = 0x9F; }
    else if (c == 0xF0) { len = 4; lo = 0x90; }
    else if (c >= 0xF1 && c <= 0xF3) len = 4;
    else if (c == 0xF4) { len = 4; hi = 0x8F; }
    else { *bad = 1; return -1; }
    for (int i = 1; i < len; i++) {
        if ((size_t)i >= n) return 0;
        uchar b = p[i];
        uchar l = i == 1 ? lo : 0x80, h = i == 1 ? hi : 0xBF;
        if (b < l || b > h) { *bad = (size_t)i; return -1; }
    }
    return len;
}
static const char kFFFD[] = "\xEF\xBF\xBD";

std::string Utf8Stream::push(std::string_view in) {
    held_.append(in);
    std::string out;
    out.reserve(held_.size());
    const uchar* p = (const uchar*)held_.data();
    size_t n = held_.size(), i = 0;
    while (i < n) {
        // fast path for ASCII runs
        if (p[i] < 0x80) { size_t j = i; while (j < n && p[j] < 0x80) j++; out.append((const char*)p + i, j - i); i = j; continue; }
        size_t bad = 0;
        int r = utf8_seq(p + i, n - i, &bad);
        if (r > 0) { out.append((const char*)p + i, (size_t)r); i += (size_t)r; }
        else if (r == 0) break;
        else { out.append(kFFFD, 3); i += bad; }
    }
    held_.erase(0, i);
    return out;
}
std::string Utf8Stream::flush() {
    std::string r = held_.empty() ? std::string() : std::string(kFFFD, 3);
    held_.clear();
    return r;
}
std::string api_utf8_sanitize(std::string_view b) {
    Utf8Stream u;
    std::string r = u.push(b);
    r += u.flush();
    return r;
}
std::string StopMatcher::push(std::string_view text) {
    if (matched_ >= 0) return "";
    buf_.append(text);
    if (stops_.empty()) { std::string r; r.swap(buf_); return r; }
    // the earliest match (first listed among those starting at the same byte)
    size_t best = std::string::npos;
    for (size_t k = 0; k < stops_.size(); k++) {
        const size_t n = stops_[k].size(), at = buf_.find(stops_[k], sent_ >= n ? sent_ - n + 1 : 0);      // not one that lies in the text sent before
        if (at != std::string::npos && (best == std::string::npos || at < best)) { best = at; matched_ = (int)k; }
    }
    if (best != std::string::npos) {
        std::string r = give(best);
        buf_.clear();
        return r;
    }
    return give(buf_.size() - hold());
}
size_t StopMatcher::hold() const {
    size_t n = 0;
    for (const std::string& s : stops_) {
        const size_t lim = std::min(s.size() - 1, buf_.size());
        for (size_t h = lim; h > n; h--)
            if (buf_.compare(buf_.size() - h, h, s, 0, h) == 0) { n = h; break; }
    }
    return n;
}
std::string StopMatcher::give(size_t n) {
    const size_t had = std::min(n, sent_);
    std::string r = buf_.substr(had, n - had);
    buf_.erase(0, n);
    sent_ -= had;
    return r;
}
void StopMatcher::resume(std::string_view sent) {
    size_t most = 0;
    for (const std::string& s : stops_) most = std::max(most, s.size());
    buf_ = sent.substr(sent.size() - std::min(sent.size(), most));
    buf_.erase(0, buf_.size() - hold());
    sent_ = buf_.size();
}
std::string StopMatcher::flush() { return matched_ >= 0 ? std::string() : give(buf_.size()); }
const std::string& StopMatcher::which() const {
    static const std::string none;
    return matched_ >= 0 ? stops_[(size_t)matched_] : none;
}

bool utf8_valid(std::string_view b) {
    const uchar* p = (const uchar*)b.data();
    size_t n = b.size(), i = 0, bad;
    while (i < n) {
        if (p[i] < 0x80) { i++; continue; }
        int r = utf8_seq(p + i, n - i, &bad);
        if (r <= 0) return false;
        i += (size_t)r;
    }
    return true;
}

void json_quote(std::string& out, std::string_view s) {
    static const char hx[] = "0123456789abcdef";
    out.push_back('"');
    const uchar* p = (const uchar*)s.data();
    size_t n = s.size(), i = 0;
    while (i < n) {
        uchar c = p[i];
        if (c < 0x80) {
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '<': out += "\\u003c"; break;
            case '>': out += "\\u003e"; break;
            case '&': out += "\\u0026"; break;
            default:
                if (c < 0x20 || c == 0x7F) { out += "\\u00"; out.push_back(hx[c >> 4]); out.push_back(hx[c & 15]); }
                else out.push_back((char)c);
            }
            i++;
            continue;
        }
        size_t bad = 0;
        int r = utf8_seq(p + i, n - i, &bad);
        if (r == 0) { out.append(kFFFD, 3); break; }          // truncated at the end of the string
        if (r < 0) { out.append(kFFFD, 3); i += bad; continue; }
        if (r == 3 && c == 0xE2 && p[i + 1] == 0x80 && (p[i + 2] == 0xA8 || p[i + 2] == 0xA9)) out += p[i + 2] == 0xA8 ? "\\u2028" : "\\u2029";
        else out.append((const char*)p + i, (size_t)r);
        i += (size_t)r;
    }
    out.push_back('"');
}
static std::string jq(std::string_view s) { std::string r; json_quote(r, s); return r; }

// ================================================================================================ traces
void feed_add(std::vector<FeedSeg>& f, char how, int n) {
    if (n <= 0) return;
    if (how == 's' && !f.empty() && f.back().how == 's') f.back().n += n;
    else f.push_back({how, n});
}
bool feed_is_prefix(const std::vector<FeedSeg>& a, const std::vector<FeedSeg>& b) {
    if (a.size() > b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].how != b[i].how || a[i].how == '?') return false;
        if (a[i].n != b[i].n && !(a[i].how == 's' && i + 1 == a.size() && a[i].n < b[i].n)) return false;
    }
    return true;
}
std::string feed_text(const std::vector<FeedSeg>& f) {
    std::string o;
    for (const FeedSeg& x : f) o += x.how + std::to_string(x.n);
    return o;
}
bool feed_parse(std::string_view s, std::vector<FeedSeg>& f) {
    f.clear();
    for (size_t i = 0; i < s.size();) {
        const char how = s[i++];
        long long n = 0;
        const size_t a = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9' && n < 1000000000) n = n * 10 + (s[i++] - '0');
        if ((how != 's' && how != 'p' && how != '?') || i == a || n < 1 || n >= 1000000000) { f.clear(); return false; }
        f.push_back({how, (int)n});
    }
    return true;
}

// ================================================================================================ JSON validation
namespace {
struct Validator {
    const char* base;
    const char* p;
    const char* end;
    int max_depth;
    size_t max_values, values = 0;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) err = strf("%s at byte %zu", what, (size_t)(p - base));
        return false;
    }
    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    static int hex(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
    bool hex4(unsigned& v) {
        if (end - p < 4) return fail("truncated \\u escape");
        v = 0;
        for (int k = 0; k < 4; k++) {
            int h = hex(p[k]);
            if (h < 0) return fail("bad hex digit in \\u escape");
            v = (v << 4) | (unsigned)h;
        }
        p += 4;
        return true;
    }
    static void put(std::string& o, unsigned cp) {
        if (cp < 0x80) o.push_back((char)cp);
        else if (cp < 0x800) { o.push_back((char)(0xC0 | (cp >> 6))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) { o.push_back((char)(0xE0 | (cp >> 12))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        else { o.push_back((char)(0xF0 | (cp >> 18))); o.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); o.push_back((char)(0x80 | (cp & 0x3F))); }
    }
    // p just after the opening quote; decodes into *out when out != nullptr, exactly as json.cpp does
    bool str(std::string* out) {
        for (;;) {
            if (p >= end) return fail("unterminated string");
            uchar c = (uchar)*p;
            if (c == '"') { p++; return true; }
            if (c < 0x20) return fail("control character in string");
            if (c >= 0x80) {
                size_t bad;
                int r = utf8_seq((const uchar*)p, (size_t)(end - p), &bad);
                if (r <= 0) return fail("invalid UTF-8 in string");
                if (out) out->append(p, (size_t)r);
                p += r;
                continue;
            }
            if (c != '\\') { if (out) out->push_back((char)c); p++; continue; }
            p++;
            if (p >= end) return fail("unterminated escape");
            char e = *p++;
            switch (e) {
            case '"': if (out) out->push_back('"'); break;
            case '\\': if (out) out->push_back('\\'); break;
            case '/': if (out) out->push_back('/'); break;
            case 'b': if (out) out->push_back('\b'); break;
            case 'f': if (out) out->push_back('\f'); break;
            case 'n': if (out) out->push_back('\n'); break;
            case 'r': if (out) out->push_back('\r'); break;
            case 't': if (out) out->push_back('\t'); break;
            case 'u': {
                unsigned cp;
                if (!hex4(cp)) return false;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char* save = p;
                        p += 2;
                        unsigned lo;
                        if (!hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { p = save; cp = 0xFFFD; }
                    } else {
                        cp = 0xFFFD;
                    }
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    cp = 0xFFFD;
                }
                if (out) put(*out, cp);
                break;
            }
            default: p--; return fail("invalid escape");
            }
        }
    }
    bool digits() {
        if (p >= end || *p < '0' || *p > '9') return false;
        while (p < end && *p >= '0' && *p <= '9') p++;
        return true;
    }
    bool number() {
        if (p < end && *p == '-') p++;
        if (p >= end || *p < '0' || *p > '9') return fail("invalid number");
        if (*p == '0') { p++; if (p < end && *p >= '0' && *p <= '9') return fail("leading zero in number"); }
        else digits();
        if (p < end && *p == '.') { p++; if (!digits()) return fail("digit expected after '.'"); }
        if (p < end && (*p == 'e' || *p == 'E')) {
            p++;
            if (p < end && (*p == '+' || *p == '-')) p++;
            if (!digits()) return fail("digit expected in exponent");
        }
        return true;
    }
    bool lit(const char* w, size_t n) {
        if ((size_t)(end - p) < n || memcmp(p, w, n) != 0) return fail("invalid literal");
        p += n;
        return true;
    }
    bool value(int depth) {
        ws();
        if (p >= end) return fail("unexpected end of input");
        if (++values > max_values) return fail("too many JSON values");
        char c = *p;
        if (c == '{') {
            if (depth >= max_depth) return fail("nesting too deep");
            p++;
            ws();
            if (p < end && *p == '}') { p++; return true; }
            std::vector<std::string> keys;
            for (;;) {
                ws();
                if (p >= end || *p != '"') return fail("object key expected");
                p++;
                keys.emplace_back();
                if (!str(&keys.back())) return false;
                ws();
                if (p >= end || *p != ':') return fail("':' expected");
                p++;
                if (!value(depth + 1)) return false;
                ws();
                if (p >= end) return fail("unterminated object");
                if (*p == ',') { p++; continue; }
                if (*p == '}') { p++; break; }
                return fail("',' or '}' expected");
            }
            std::sort(keys.begin(), keys.end());
            for (size_t k = 1; k < keys.size(); k++)
                if (keys[k] == keys[k - 1]) { err = "duplicate object key \"" + api_utf8_sanitize(keys[k].substr(0, 64)) + "\""; return false; }
            return true;
        }
        if (c == '[') {
            if (depth >= max_depth) return fail("nesting too deep");
            p++;
            ws();
            if (p < end && *p == ']') { p++; return true; }
            for (;;) {
                if (!value(depth + 1)) return false;
                ws();
                if (p >= end) return fail("unterminated array");
                if (*p == ',') { p++; continue; }
                if (*p == ']') { p++; break; }
                return fail("',' or ']' expected");
            }
            return true;
        }
        if (c == '"') { p++; return str(nullptr); }
        if (c == 't') return lit("true", 4);
        if (c == 'f') return lit("false", 5);
        if (c == 'n') return lit("null", 4);
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        return fail("unexpected character");
    }
};
} // namespace

std::string json_validate(std::string_view t, int max_depth, size_t max_values) {
    Validator v{t.data(), t.data(), t.data() + t.size(), max_depth, max_values};
    if (t.size() >= 3 && (uchar)t[0] == 0xEF && (uchar)t[1] == 0xBB && (uchar)t[2] == 0xBF) v.p += 3;
    if (!v.value(0)) return v.err.empty() ? std::string("invalid JSON") : v.err;
    v.ws();
    if (v.p != v.end) { v.fail("trailing characters after the JSON value"); return v.err; }
    return "";
}

// ================================================================================================ chat page
static const char kPage[] = R"HTML(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChonkStream chat</title>
<style nonce="__NC_NONCE__">
:root{color-scheme:light dark;--fg:#1d1d1f;--bg:#fafafa;--mut:#6e6e73;--u:#e8eefc;--a:#fff;--bd:#d2d2d7}
@media (prefers-color-scheme:dark){:root{--fg:#eee;--bg:#161618;--mut:#98989d;--u:#23304d;--a:#1f1f22;--bd:#3a3a3c}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);display:flex;flex-direction:column;height:100vh}
header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:8px 12px;border-bottom:1px solid var(--bd);font-size:13px}
header b{font-size:15px}header label{color:var(--mut)}input,select,textarea,button{font:inherit;color:inherit;background:var(--a);border:1px solid var(--bd);border-radius:6px;padding:4px 6px}
#log{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:10px}
.m{max-width:900px;width:100%;margin:0 auto;padding:8px 12px;border-radius:8px;border:1px solid var(--bd);white-space:pre-wrap;word-wrap:break-word}
.user{background:var(--u)}.assistant{background:var(--a)}.err{color:#d33}
details{color:var(--mut);font-size:13px;margin-bottom:4px}details div{white-space:pre-wrap}
.st{color:var(--mut);font-size:12px;margin-top:4px}
footer{display:flex;gap:8px;padding:10px 12px;border-top:1px solid var(--bd);max-width:924px;width:100%;margin:0 auto}
textarea{flex:1;resize:vertical;min-height:44px;max-height:40vh}button{cursor:pointer;padding:4px 14px}button:disabled{opacity:.5;cursor:default}
</style></head><body>
<header><b>ChonkStream</b><span id="model"></span>
<label>effort <select id="effort"><option>low</option><option selected>high</option><option>max</option></select></label>
<label>temperature <input id="temp" type="number" min="0" max="2" step="0.1" value="0.7" style="width:5em"></label>
<label>max tokens <input id="maxt" type="number" min="1" value="2048" style="width:6em"></label>
<label>system <input id="sys" placeholder="(none)" style="width:14em"></label>
<label>API key <input id="key" type="password" style="width:9em"></label>
<button id="new">New chat</button></header>
<div id="log"></div>
<footer><textarea id="in" placeholder="Message (Enter to send, Shift+Enter for a new line)"></textarea>
<button id="send">Send</button><button id="stop" disabled>Stop</button></footer>
<script nonce="__NC_NONCE__">
"use strict";
const $=id=>document.getElementById(id);
let msgs=[],ctl=null;
$("key").value=localStorage.getItem("nc_key")||"";
$("key").onchange=()=>localStorage.setItem("nc_key",$("key").value);
function hdrs(){const h={"Content-Type":"application/json"};if($("key").value)h["Authorization"]="Bearer "+$("key").value;return h;}
fetch("/v1/models",{headers:hdrs()}).then(r=>r.json()).then(j=>{if(j.data&&j.data[0])$("model").textContent=j.data[0].id;}).catch(()=>{});
function box(cls){const d=document.createElement("div");d.className="m "+cls;$("log").appendChild(d);return d;}
function scroll(){const l=$("log");l.scrollTop=l.scrollHeight;}
$("new").onclick=()=>{if(ctl)ctl.abort();msgs=[];$("log").textContent="";};
$("stop").onclick=()=>{if(ctl)ctl.abort();};
$("in").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send();}});
$("send").onclick=send;
async function send(){
  const text=$("in").value;if(!text.trim()||ctl)return;
  $("in").value="";
  if(msgs.length===0&&$("sys").value.trim())msgs.push({role:"system",content:$("sys").value});
  msgs.push({role:"user",content:text});box("user").textContent=text;
  const a=box("assistant"),det=document.createElement("details"),sum=document.createElement("summary"),rs=document.createElement("div"),body=document.createElement("div"),st=document.createElement("div");
  sum.textContent="reasoning";det.appendChild(sum);det.appendChild(rs);det.style.display="none";st.className="st";
  a.appendChild(det);a.appendChild(body);a.appendChild(st);scroll();
  let content="",reasoning="",t0=performance.now(),t1=0,n=0,usage=null,fin="";
  ctl=new AbortController();$("send").disabled=true;$("stop").disabled=false;st.textContent="waiting...";
  try{
    const r=await fetch("/v1/chat/completions",{method:"POST",headers:hdrs(),signal:ctl.signal,body:JSON.stringify({
      messages:msgs,stream:true,stream_options:{include_usage:true},reasoning_effort:$("effort").value,
      temperature:Number($("temp").value),max_tokens:Number($("maxt").value)})});
    if(!r.ok){let m=r.status+" "+r.statusText;try{m=(await r.json()).error.message;}catch(e){}throw new Error(m);}
    const rd=r.body.getReader(),dec=new TextDecoder();let buf="";
    for(;;){
      const {value,done}=await rd.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      let k;
      while((k=buf.indexOf("\n\n"))>=0){
        const ev=buf.slice(0,k);buf=buf.slice(k+2);
        for(const line of ev.split("\n")){
          if(!line.startsWith("data: "))continue;
          const d=line.slice(6);if(d==="[DONE]")continue;
          const j=JSON.parse(d);
          if(j.error)throw new Error(j.error.message);
          if(j.usage)usage=j.usage;
          const c=j.choices&&j.choices[0];if(!c)continue;
          if(c.finish_reason)fin=c.finish_reason;
          const dl=c.delta||{};
          if(dl.reasoning_content){if(!t1)t1=performance.now();n++;reasoning+=dl.reasoning_content;rs.textContent=reasoning;det.style.display="";}
          if(dl.content){if(!t1)t1=performance.now();n++;content+=dl.content;body.textContent=content;}
          st.textContent="generating...";scroll();
        }
      }
    }
    const s=(performance.now()-(t1||t0))/1000;
    st.textContent=(usage?usage.prompt_tokens+" prompt ("+((usage.prompt_tokens_details||{}).cached_tokens||0)+" cached) + "+usage.completion_tokens+" generated tokens":n+" chunks")+
      (usage&&s>0?", "+(usage.completion_tokens/s).toFixed(1)+" tokens/s":"")+(fin?", "+fin:"");
  }catch(e){
    if(e.name==="AbortError")st.textContent="stopped";else{const x=document.createElement("div");x.className="err";x.textContent=e.message;a.appendChild(x);st.textContent="";}
  }
  if(content||reasoning){const m={role:"assistant",content:content};if(reasoning)m.reasoning_content=reasoning;msgs.push(m);}
  else msgs.pop();
  ctl=null;$("send").disabled=false;$("stop").disabled=true;$("in").focus();
}
</script></body></html>
)HTML";
const char* chat_page_html() { return kPage; }

// ================================================================================================ jobs
namespace {

struct Ev {
    enum Kind { CONTENT, REASONING, FINISH, ERROR, TOOL, ARGS, LOGPROB, PROGRESS, INTERNALS } k;
    std::string text;           // CONTENT / REASONING; ERROR message; TOOL name; ARGS piece; LOGPROB / PROGRESS / INTERNALS its JSON object;
                                // FINISH the matched stop string (A7)
    int index = 0;              // TOOL / ARGS: the call index; LOGPROB: 0 content, 1 reasoning
    FinishReason why = FinishReason::Stop;
    Usage usage;
    int status = 0;
    std::string code;
};

struct Job final : TokenSink {
    ChatRequest req;
    bool include_usage = false;
    long long created = 0;
    std::string peer;
    bool remote = false;                 // asked by a visitor from another computer
    Clock::time_point t_submit = Clock::now(), t_start;
    // GET /v1/requests. kind "chat" runs Generator::chat; any other kind runs `work` on the engine thread (it must end
    // with finish() or error()). state: 0 queued, 1 ingesting, 2 generating, 3 running (not a chat).
    std::string kind = "chat";
    std::function<void(Job&)> work;
    ApiReply reply;                       // the result of `work` (written before finish())
    std::atomic<int> state{0};
    std::atomic<int> c_prompt{0}, c_cached{0}, c_ingested{0}, c_generated{0}, c_reasoning{0};
    bool detached = false;                // queued by hooks::request_vram(): no client waits for it
    bool low = false;                     // local_chat(): gives way to every other job
    std::atomic<bool> yielded{false};     // ... and has done so (cancel is set too)
    std::atomic<bool> api_cancel{false};  // POST /v1/requests/<id>/cancel (cancel is set too)

    std::mutex m;
    std::condition_variable cv;
    std::deque<Ev> evs;
    bool closed = false;                 // finish / error delivered (guarded by m)
    std::atomic<bool> cancel{false};
    Utf8Stream u_content, u_reason;      // generation thread only
    // tool calls (generation thread only): arguments are sent with their surrounding white space stripped: leading
    // space is dropped, trailing space is held until more text follows it
    Utf8Stream u_args;
    int args_index = -1;
    bool args_seen = false;
    std::string args_hold;

    void push(Ev&& e) {
        {
            std::lock_guard<std::mutex> g(m);
            if (closed) return;
            if (e.k == Ev::FINISH || e.k == Ev::ERROR) closed = true;
            evs.push_back(std::move(e));
        }
        cv.notify_all();
    }
    bool is_closed() { std::lock_guard<std::mutex> g(m); return closed; }
    // A4: the first line at once, then at most 2 per second, plus the last one (generation thread)
    Clock::time_point t_progress{};
    bool progress_any = false, progress_end = false;
    void progress(int done, int total, double elapsed_ms) override {
        if (!req.stream || !req.include_progress || progress_end) return;
        const auto now = Clock::now();
        progress_end = done >= total;
        if (progress_any && !progress_end && now - t_progress < std::chrono::milliseconds(500)) return;
        progress_any = true;
        t_progress = now;
        push({Ev::PROGRESS, strf("{\"phase\":\"ingest\",\"done\":%d,\"total\":%d,\"elapsed_ms\":%.0f}", done, total, elapsed_ms)});
    }

    bool cancelled() const override { return cancel.load(); }
    // An incomplete character held back on one channel can only be completed by more text of the same channel:
    // when the other channel speaks, it is given up (U+FFFD) first, so that the text of each channel is emitted
    // in the order it was produced (never a reasoning delta that belongs before content already sent).
    void content(std::string_view s) override {
        if (s.empty()) return;
        end_args();
        if (u_reason.pending()) push({Ev::REASONING, u_reason.flush()});
        std::string t = u_content.push(s);
        if (!t.empty()) push({Ev::CONTENT, std::move(t)});
    }
    void reasoning(std::string_view s) override {
        if (s.empty() || !req.include_reasoning) return;      // A10 include_reasoning:false: nothing is sent
        end_args();
        if (u_content.pending()) push({Ev::CONTENT, u_content.flush()});
        std::string t = u_reason.push(s);
        if (!t.empty()) push({Ev::REASONING, std::move(t)});
    }
    void flush_text() {
        std::string r = u_reason.flush(), c = u_content.flush();
        if (!r.empty()) push({Ev::REASONING, std::move(r)});
        if (!c.empty()) push({Ev::CONTENT, std::move(c)});
    }
    void args_text(const std::string& t) {
        std::string out;
        const u8* p = (const u8*)t.data();
        size_t n = t.size(), i = 0;
        while (i < n) {
            u32 cp; int len;
            utf8_next(p + i, n - i, &cp, &len);
            if (len < 1) len = 1;
            std::string_view c(t.data() + i, (size_t)len);
            i += (size_t)len;
            if (all_space(c)) { if (args_seen) args_hold.append(c); continue; }
            args_seen = true;
            out += args_hold;
            args_hold.clear();
            out.append(c);
        }
        if (!out.empty()) { Ev e{Ev::ARGS, std::move(out)}; e.index = args_index; push(std::move(e)); }
    }
    void end_args() {
        if (args_index >= 0) args_text(u_args.flush());
        args_index = -1;
        args_seen = false;
        args_hold.clear();
    }
    void tool_call(int index, std::string_view name) override {
        flush_text();
        end_args();
        Ev e{Ev::TOOL, api_utf8_sanitize(name)};
        e.index = index;
        push(std::move(e));
        args_index = index;
    }
    void tool_args(int index, std::string_view piece) override {
        if (piece.empty() || index != args_index) return;
        args_text(u_args.push(piece));
    }
    void logprob(int channel, const TokenLogprob& lp) override {
        if (!req.logprobs || (channel != 0 && channel != 1) || (channel == 1 && !req.include_reasoning)) return;
        auto num = [](double v) { return std::isfinite(v) ? strf("%.9g", v) : std::string("-9999.0"); };
        auto entry = [&](std::string& o, const std::string& b, double v) {
            o += "{\"token\":";
            json_quote(o, api_utf8_sanitize(b));
            o += ",\"logprob\":" + num(v) + ",\"bytes\":[";
            for (size_t i = 0; i < b.size(); i++) { if (i) o += ','; o += std::to_string((unsigned)(u8)b[i]); }
            o += "]";
        };
        std::string o;
        entry(o, lp.bytes, lp.logprob);
        o += ",\"top_logprobs\":[";
        for (size_t i = 0; i < lp.top.size(); i++) {
            if (i) o += ',';
            entry(o, lp.top[i].first, lp.top[i].second);
            o += "}";
        }
        o += "]}";
        Ev e{Ev::LOGPROB, std::move(o)};
        e.index = channel;
        push(std::move(e));
    }
    // recordings are up to 1000 times larger than the text: the generation waits while the client has 32 MB to read
    std::atomic<size_t> int_pending{0};
    void internals(std::string json) override {
        while (int_pending.load() > ((size_t)32 << 20) && !cancel.load() && !is_closed()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        int_pending += json.size();
        push({Ev::INTERNALS, std::move(json)});
    }
    std::string stop_hit;                // generation thread; sent with the FINISH event
    void stop_matched(std::string_view s) override { stop_hit.assign(s.data(), s.size()); }
    void finish(FinishReason why, const Usage& u) override {
        flush_text();
        end_args();
        Ev e{Ev::FINISH, stop_hit};
        e.why = why;
        e.usage = u;
        push(std::move(e));
    }
    void error(int status, const std::string& msg, const std::string& code) override {
        Ev e{Ev::ERROR, api_utf8_sanitize(msg)};
        e.status = (status >= 400 && status <= 599) ? status : 500;
        e.code = code;
        push(std::move(e));
    }
    void counts(int prompt, int cached, int ingested, int generated, int reasoning) override {
        c_prompt.store(prompt, std::memory_order_relaxed);
        c_cached.store(cached, std::memory_order_relaxed);
        c_ingested.store(ingested, std::memory_order_relaxed);
        c_generated.store(generated, std::memory_order_relaxed);
        c_reasoning.store(reasoning, std::memory_order_relaxed);
        if (state.load(std::memory_order_relaxed) == 1 && (generated > 0 || (prompt > 0 && ingested >= prompt - cached)))
            state.store(2, std::memory_order_relaxed);
    }
};

// Content-Type application/json, optionally with charset=utf-8
bool is_json_type(const std::string* ct) {
    if (!ct) return false;
    std::string v = http::to_lower(*ct);
    size_t semi = v.find(';');
    std::string mt = v.substr(0, semi);
    while (!mt.empty() && (mt.back() == ' ' || mt.back() == '\t')) mt.pop_back();
    bool ok = mt == "application/json";
    if (ok && semi != std::string::npos) {
        std::string prm = v.substr(semi + 1);
        prm.erase(std::remove_if(prm.begin(), prm.end(), [](char c) { return c == ' ' || c == '\t' || c == '"'; }), prm.end());
        if (prm.compare(0, 8, "charset=") == 0 && prm != "charset=utf-8") ok = false;
    }
    return ok;
}

std::string err_body(const std::string& msg, const char* type, const std::string& param = "", const std::string& code = "") {
    std::string r = "{\"error\":{\"message\":";
    json_quote(r, msg);
    r += ",\"type\":";
    json_quote(r, type);
    r += ",\"param\":";
    if (param.empty()) r += "null"; else json_quote(r, param);
    r += ",\"code\":";
    if (code.empty()) r += "null"; else json_quote(r, code);
    r += "}}";
    return r;
}
const char* err_type(int status) {
    switch (status) {
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 503: return "overloaded_error";
    }
    return status >= 500 ? "server_error" : "invalid_request_error";
}

struct BadParam {
    std::string msg, param, code;
};

// splitmix64 over the clock and a counter: 24 lower-case hex digits (chat ids, tool call ids)
std::string hex24(unsigned long long counter) {
    unsigned long long x = (unsigned long long)Clock::now().time_since_epoch().count() ^ (counter * 0x9E3779B97F4A7C15ull);
    std::string s;
    for (int k = 0; k < 2; k++) {
        x += 0x9E3779B97F4A7C15ull;
        unsigned long long z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        s += strf(k == 0 ? "%016llx" : "%08llx", k == 0 ? z : (z & 0xFFFFFFFFull));
    }
    return s;
}

// "127.0.0.1:5000", "::1:5000", "::ffff:127.0.0.1:5000" (http.cpp: address ":" port)
bool peer_is_local(const std::string& peer) {
    std::string a = peer.substr(0, peer.rfind(':'));
    if (a.compare(0, 7, "::ffff:") == 0) a.erase(0, 7);
    return http::is_loopback_address(a);
}

// hooks::health(): the value of one member ("" if no hook gives it). A hook returns `"a":..,"b":..`.
std::string health_member(const std::string& name) {
    const std::string key = "\"" + name + "\":";
    for (const auto& h : hooks::health()) {
        const std::string m = h ? h() : std::string();
        int depth = 0;
        bool str = false;
        for (size_t i = 0, from = 0; i <= m.size(); i++) {
            const char c = i < m.size() ? m[i] : ',';
            if (i < m.size() && str) { if (c == '\\') i++; else if (c == '"') str = false; continue; }
            if (c == '"') str = true;
            else if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') depth--;
            else if (c == ',' && depth == 0) {
                while (from < i && (m[from] == ' ' || m[from] == '\n')) from++;
                if (m.compare(from, key.size(), key) == 0) return m.substr(from + key.size(), i - from - key.size());
                from = i + 1;
            }
        }
    }
    return "";
}

} // namespace

// ================================================================================================ server impl
struct ApiServer::Impl {
    Generator& gen;
    ApiOptions opt;
    GeneratorInfo info;
    std::unique_ptr<http::Server> http;
    std::unique_ptr<WorkspaceStore> store;
    std::unique_ptr<WorkspaceBackup> backup;             // with the store
    std::string token;                       // X-NC-Token of this start (guard.h)
    std::string visitor_token;               // the one of the pages of remote visitors: it never makes anybody local
    remote::Tries tries;                     // their wrong keys
    struct Who { bool remote = false, key = false; };       // key: a remote visitor gave the right one

    std::mutex qm;
    std::condition_variable qcv;
    std::deque<std::shared_ptr<Job>> queue;
    std::shared_ptr<Job> current;
    bool stopping = false;
    std::mutex stop_mu;
    std::atomic<unsigned long long> n_chat{0}, n_done{0}, n_cancel{0}, n_busy{0}, n_err{0}, id_counter{0};
    // /metrics: tokens of every job that ended (record())
    std::atomic<unsigned long long> t_prompt{0}, t_cached{0}, t_gen{0}, t_reason{0}, n_pc_hits{0};
    // hooks::request_vram() may be called from another thread at any time, also after this server is gone
    struct Self { std::mutex mu; Impl* p = nullptr; };
    std::shared_ptr<Self> self = std::make_shared<Self>();
    // loading state: model_id is constant from the constructor on; info, version_final and fp_final are written once
    // by set_ready() before ready_ is raised (release) and only read after ready_ was seen (acquire)
    std::atomic<bool> ready_{true};
    std::string model_id, version_final, fp_final;
    Clock::time_point t_created = Clock::now();

    Impl(Generator& g, const ApiOptions& o) : gen(g), opt(o) {}
    bool is_ready() const { return ready_.load(std::memory_order_acquire); }
    const std::string& fingerprint() const { return is_ready() ? fp_final : opt.system_fingerprint; }
    std::string fp_member() const {          // ,"system_fingerprint":"..." or ""
        const std::string& f = fingerprint();
        return f.empty() ? std::string() : ",\"system_fingerprint\":" + jq(f);
    }

    void log(const std::string& s) { if (opt.log) opt.log(s); }
    bool admit(const http::Request& rq, http::Exchange& ex, const hooks::Route*& hook, Who& who);
    void handle(http::Request& rq, http::Exchange& ex);
    // "" or why the model has nothing to answer: only a snapshot may end with a system or an assistant message
    static std::string last_error(const ChatRequest& r) {
        const ChatMessage& m = r.messages.back();
        if (r.cont || m.role == "user" || m.role == "tool") return "";
        if (m.role == "system") return "there is no user message to answer";
        if (!m.tool_calls.empty()) return "the last message holds tool calls: send their results (role tool) after it";
        return "the last message is an answer of the assistant: send a user message after it, or \"continue\": true to go on with this answer";
    }
    void send_error(http::Exchange& ex, int status, const std::string& msg, const std::string& param = "",
                    const std::string& code = "", std::vector<http::Header> extra = {}) {
        ex.respond(status, "application/json", err_body(msg, err_type(status), param, code), extra);
    }
    bool parse_chat(const Json& j, ChatRequest& r, bool& include_usage, BadParam& bad);
    void chat(http::Request& rq, http::Exchange& ex, const Who& who);
    void handle_workspace(http::Request& rq, http::Exchange& ex);
    void handle_backup(http::Request& rq, http::Exchange& ex);
    void handle_hook(const hooks::Route& rt, http::Request& rq, http::Exchange& ex, const Who& who);
    void health(http::Exchange& ex, const Who& who);
    void metrics(http::Exchange& ex);
    void admin(http::Request& rq, http::Exchange& ex, const Who& who);
    bool on_this_machine(const http::Request& rq, const Who& who) const;
    void queue_vram(const std::string& mode, double gb);
    std::string drop_state(Generator::StateMatch match);
    // qm held: no room for one more client job (the jobs of request_vram() and local_chat() do not count)
    bool queue_full() const {
        const int n = (int)std::count_if(queue.begin(), queue.end(), [](const std::shared_ptr<Job>& j) { return !j->detached && !j->low; });
        return stopping || n >= std::max(opt.max_queue, 0) + (current && !current->low ? 0 : 1);
    }
    // qm held, a job of a client was queued: the background job that runs gives way
    void yield_low() {
        if (!current || !current->low || current->cancel) return;
        current->yielded = true;
        current->cancel = true;
    }
    std::atomic<long long> t_client{0};      // when the last job of a client ended (steady clock, ms; 0 = none yet)
    static long long steady_ms() { return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }
    LocalAnswer local_chat(const LocalChat& q);
    // The end of a job: token counters and the request log. sent = the HTTP status (499: the client had left); r = the
    // request once it was parsed (chat); u = the usage of a finished answer, else the live counts of the job are taken.
    void record(const std::string& id, const char* kind, const char* outcome, int sent, const std::string& code = "", const Job* j = nullptr,
                const ChatRequest* r = nullptr, const Usage* u = nullptr, const char* finish = nullptr, const std::string* text = nullptr);
    void tokenize(http::Request& rq, http::Exchange& ex);
    void detokenize(http::Request& rq, http::Exchange& ex);
    void list_requests(http::Exchange& ex);
    void cancel_request(const std::string& id, http::Request& rq, http::Exchange& ex, const Who& who);
    bool read_json_body(http::Request& rq, http::Exchange& ex, Json& out, bool allow_empty);
    void handle_sessions(http::Request& rq, http::Exchange& ex);
    void run_job(http::Request& rq, http::Exchange& ex, const char* kind, std::function<void(TokenSink&, ApiReply&)> fn);
    void send_reply(http::Exchange& ex, const ApiReply& a, std::vector<http::Header> extra = {}) {
        if (a.status >= 400) return send_error(ex, a.status, a.message, a.param, a.code, extra);
        extra.push_back({"Cache-Control", "no-store"});
        ex.respond(a.status, "application/json", a.body, extra);
    }
    std::string new_id();
    std::string model_json() const;
};

std::string ApiServer::Impl::new_id() { return "chatcmpl-" + hex24(++id_counter); }

std::string ApiServer::Impl::model_json() const {
    return "{\"id\":" + jq(info.model_id) + ",\"object\":\"model\",\"created\":0,\"owned_by\":\"nc\",\"context_length\":" +
           std::to_string(info.context_length) + ",\"vision\":" + (info.vision ? "true" : "false") + fp_member() + "}";
}

static bool starts_with(const std::string& s, const char* p) { return s.compare(0, strlen(p), p) == 0; }
// a prefix matches itself and everything below it ("/" follows)
static bool prefix_match(const std::string& path, const std::string& prefix) {
    return path.size() >= prefix.size() && path.compare(0, prefix.size(), prefix) == 0 &&
           (path.size() == prefix.size() || path[prefix.size()] == '/');
}

// The checks of guard.h and remote.h, before any route: from the head of the request alone, so that the HTTP layer also runs them
// before it reads a body. false: refused, answered here. hook: the hook route of the path, if it is one.
bool ApiServer::Impl::admit(const http::Request& rq, http::Exchange& ex, const hooks::Route*& hook, Who& who) {
    const std::string& path = rq.path;
    const guard::RouteRule* rule = guard::find_route(path);
    auto refuse = [&](int status, const std::string& msg, const char* code, std::vector<http::Header> extra = {}) {
        send_error(ex, status, msg, "", code, std::move(extra));
        return false;
    };
    // a request without Host (HTTP/1.0) does not come from a browser
    if (opt.check_host) {
        const std::string* h = rq.header("host");
        if (h && !guard::host_allowed(*h, opt.http.bind, opt.allow_hosts))
            return refuse(403, "the Host header must name this machine (localhost), or a name given with --allow-host", "host_not_allowed");
    }
    const remote::Visitor visitor = remote::visitor(rq, opt.http.bind, opt.door, token);
    if (visitor == remote::Visitor::PassedOn)
        return refuse(403, "a proxy or a tunnel passed this request on for another computer, and this server is for this computer only. To open it, start it with "
                           "--allow-remote and a key (docs/SECURITY-MODEL.md)", "not_open");
    who.remote = visitor == remote::Visitor::Remote;
    const bool page = rule && rule->access == guard::Access::Page;
    if (page ? !guard::page_request_ok(rq) : guard::foreign_origin(rq))
        return refuse(403, "requests from a web page of another origin are refused", "foreign_origin");
    const bool get = rq.method == "GET" || rq.method == "HEAD";
    std::string allow;
    if (!rule || rule->part == guard::Part::Hook) {
        if (starts_with(path, "/api/"))
            for (const hooks::Route& rt : hooks::routes())
                if (prefix_match(path, rt.prefix)) { hook = &rt; break; }
        if (hook) allow = "GET, HEAD, POST, PUT, DELETE, OPTIONS";       // the hook checks its own methods (405)
        else if (path == "*" && rq.method == "OPTIONS") allow = "GET, HEAD, POST, PUT, DELETE, OPTIONS";
    } else if (!(page && !opt.serve_page) && !(rule->part == guard::Part::Workspace && !store)) allow = rule->methods;
    if (allow.empty()) return refuse(404, "unknown route " + api_utf8_sanitize(path.substr(0, 200)), "not_found");
    if (rq.method == "OPTIONS") { ex.respond(204, "", "", {{"Allow", allow}}); return false; }
    bool ok_method = (allow.find("GET") != std::string::npos && get) ||
                     (allow.find("POST") != std::string::npos && rq.method == "POST") ||
                     (allow.find("PUT") != std::string::npos && rq.method == "PUT") ||
                     (allow.find("DELETE") != std::string::npos && rq.method == "DELETE");
    if (!ok_method) return refuse(405, "method " + rq.method + " not allowed on " + path, "method_not_allowed", {{"Allow", allow}});
    const guard::Access access = rule ? rule->access : guard::Access::Private;       // a hook without a line in the table
    std::string key;
    if (const std::string* a = rq.header("authorization"); a && a->size() > 7 && http::iequals(std::string_view(*a).substr(0, 7), "bearer ")) {
        key = a->substr(7);
        while (!key.empty() && key.front() == ' ') key.erase(0, 1);
    }
    if (who.remote && !key.empty()) {            // on every route: also the page and /health look different with the key
        const int wait = tries.pause(rq.peer);
        if (wait) return refuse(429, "too many wrong keys from this address: try again in " + std::to_string(wait) + " s", "too_many_wrong_keys", {{"Retry-After", std::to_string(wait)}});
        who.key = !opt.api_key.empty() && guard::equal_secret(key, opt.api_key);
        if (!who.key) {
            const int n = tries.wrong(rq.peer, key), pause = tries.pause(rq.peer);
            if (n) log(remote::Tries::address(rq.peer) + strf(": wrong API key (%d)", n) + (pause ? strf(", next try in %d s", pause) : std::string()));
            return refuse(401, "wrong API key", "invalid_api_key", {{"WWW-Authenticate", "Bearer"}});
        }
    }
    if (access != guard::Access::Page && access != guard::Access::Status && (who.remote || !opt.api_key.empty())) {
        const bool ok = who.remote ? who.key : guard::equal_secret(key, opt.api_key);
        if (!ok) return refuse(401, "missing or invalid API key (Authorization: Bearer <key>)", "invalid_api_key", {{"WWW-Authenticate", "Bearer"}});
    }
    if (access == guard::Access::Private) {
        const unsigned need = (rule ? rule->needs() : (unsigned)guard::F_Never) & opt.door.closed(who.remote) & ~guard::F_Any;
        if (need) {
            const std::string n = remote::names(need);
            return refuse(403, "closed to other computers: " + (n.empty() ? path + " is only for the computer the engine runs on" : n + ". It is opened there, at the start of the server, with --remote-" +
                               (n.find(',') == std::string::npos ? n : "NAME for each")), "closed_to_remote");
        }
        const std::string* t = rq.header("x-nc-token");
        if (!t || !guard::equal_secret(*t, who.remote ? visitor_token : token))
            return refuse(403, "this route needs the X-NC-Token of the running server: reload the chat page; a script finds it in "
                               "run\\server-<port>.json of the data folder", "invalid_token");
    }
    return true;
}

void ApiServer::Impl::handle(http::Request& rq, http::Exchange& ex) {
    const hooks::Route* hook = nullptr;
    Who who;
    if (!admit(rq, ex, hook, who)) return;
    const std::string& path = rq.path;
    const guard::RouteRule* rule = guard::find_route(path);
    const guard::Access access = rule ? rule->access : guard::Access::Private;
    const bool page = access == guard::Access::Page, get = rq.method == "GET" || rq.method == "HEAD", ready = is_ready();
    if (page) {
        const std::string nonce = guard::random_secret(16);
        // a remote visitor gets a token only with the key: the page asks for it, then reads itself again (renewToken in chat.html)
        ex.respond(200, "text/html; charset=utf-8",
                   guard::render_page(opt.page_html.empty() ? std::string_view(kPage) : std::string_view(opt.page_html), nonce,
                                      !who.remote ? token : who.key ? visitor_token : std::string()),
                   {{"Cache-Control", "no-store"}, {"Cross-Origin-Opener-Policy", "same-origin"}, {"Content-Security-Policy", guard::page_policy(nonce)}});
        return;
    }
    if (path == "/health") return health(ex, who);
    if (path == "/metrics") return metrics(ex);
    // ---- while the model loads: the engine routes wait (the chat route answers with its request id)
    if (!ready && path != "/v1/chat/completions" && (starts_with(path, "/v1/") || (prefix_match(path, "/api/sessions") && !get) || prefix_match(path, "/api/admin")))
        return send_error(ex, 503, "the model is still loading; retry in a few seconds", "", "model_loading", {{"Retry-After", "2"}});
    if (hook) return handle_hook(*hook, rq, ex, who);
    if (rule->part == guard::Part::Workspace) return handle_workspace(rq, ex);
    if (prefix_match(path, "/api/admin")) return admin(rq, ex, who);
    if (access == guard::Access::Private) return handle_sessions(rq, ex);
    if (path == "/v1/models") {
        ex.respond(200, "application/json", "{\"object\":\"list\",\"data\":[" + model_json() + "]}");
        return;
    }
    if (path.compare(0, 11, "/v1/models/") == 0) {
        if (path.substr(11) != info.model_id) return send_error(ex, 404, "unknown model", "model", "model_not_found");
        ex.respond(200, "application/json", model_json());
        return;
    }
    if (path == "/v1/tokenize") return tokenize(rq, ex);
    if (path == "/v1/detokenize") return detokenize(rq, ex);
    if (path == "/v1/requests") return list_requests(ex);
    if (prefix_match(path, "/v1/requests")) return cancel_request(path.substr(13, path.size() - 20), rq, ex, who);      // "/v1/requests/<id>/cancel"
    chat(rq, ex, who);
}

// A POST / PUT body: application/json and valid JSON. allow_empty: no body at all is accepted as {} (any type).
bool ApiServer::Impl::read_json_body(http::Request& rq, http::Exchange& ex, Json& out, bool allow_empty) {
    if (allow_empty && rq.body.empty()) { out = Json::parse("{}", 2); return true; }
    if (!is_json_type(rq.header("content-type"))) { send_error(ex, 415, "Content-Type must be application/json (UTF-8)"); return false; }
    std::string verr = json_validate(rq.body);
    if (!verr.empty()) { send_error(ex, 400, "malformed JSON body: " + verr, "", "invalid_json"); return false; }
    out = Json::parse(rq.body.data(), rq.body.size());
    return true;
}

// ---- hook routes (hooks.h): after the Host and key checks; the body of a POST / PUT is checked JSON ("{}" if empty)
void ApiServer::Impl::handle_hook(const hooks::Route& rt, http::Request& rq, http::Exchange& ex, const Who& who) {
    hooks::HttpCall c;
    c.method = rq.method;
    c.path = rq.path;
    c.query = rq.query;
    c.engine_ready = is_ready();
    c.closed = opt.door.closed(who.remote);
    const std::string* site = rq.header("sec-fetch-site");       // a browser sets it, a page cannot
    c.page = !who.remote && site && *site == "same-origin";
    c.gone = [&ex] { return ex.client_gone() || ex.stopping(); };
    if (rq.method == "POST" || rq.method == "PUT") {
        if (rq.body.empty()) c.body = "{}";
        else {
            if (!is_json_type(rq.header("content-type"))) return send_error(ex, 415, "Content-Type must be application/json (UTF-8)");
            std::string verr = json_validate(rq.body);
            if (!verr.empty()) return send_error(ex, 400, "malformed JSON body: " + verr, "", "invalid_json");
            c.body.swap(rq.body);
        }
    }
    hooks::HttpReply r;
    bool mine = false;
    try {
        mine = rt.fn(c, r);
    } catch (const std::exception& e) {
        return send_error(ex, 500, std::string("route failure: ") + e.what());
    }
    if (!mine) return send_error(ex, 404, "unknown route " + api_utf8_sanitize(rq.path.substr(0, 200)), "", "not_found");
    std::vector<http::Header> hd;
    bool cc = false;
    for (auto& h : r.headers) { hd.push_back({h.first, h.second}); cc = cc || http::iequals(h.first, "cache-control"); }
    if (!cc && r.content_type == "application/json") hd.push_back({"Cache-Control", "no-store"});
    ex.respond(r.status, r.content_type, r.body, hd);
}

// ---- GET /health (A17); while loading: the load state of hooks::load_state()
void ApiServer::Impl::health(http::Exchange& ex, const Who& who) {
    const bool ready = is_ready();
    const unsigned closed = opt.door.closed(who.remote);
    if (who.remote && !who.key) {               // enough for the page to ask for the key
        ex.respond(200, "application/json", std::string("{\"status\":\"") + (ready ? "ok" : "loading") + "\",\"access\":{\"remote\":true,\"key_needed\":true}}", {{"Cache-Control", "no-store"}});
        return;
    }
    bool busy;
    size_t q;
    {
        std::lock_guard<std::mutex> g(qm);
        busy = current != nullptr;
        q = queue.size();
    }
    std::string phase, err;
    double progress = -1;
    {
        hooks::LoadState& ls = hooks::load_state();
        std::lock_guard<std::mutex> g(ls.mu);
        phase = ls.phase;
        progress = ls.progress;
        err = ls.error;
    }
    const char* status = hooks::device_lost().load() ? "device_lost" : !err.empty() ? "error" : ready ? "ok" : "loading";
    std::string hb = std::string("{\"status\":\"") + status + "\",\"model\":" + jq(model_id) + ",\"busy\":" + (busy ? "true" : "false") +
                     ",\"queued\":" + std::to_string(q);
    if (!ready || !err.empty()) {
        hb += ",\"loading\":{\"phase\":" + jq(ready ? "ready" : phase);
        hb += std::isfinite(progress) && progress >= 0 ? strf(",\"progress\":%.3f", std::min(progress, 1.0)) : std::string(",\"progress\":-1");
        hb += strf(",\"elapsed_ms\":%lld", (long long)std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_created).count());
        if (!err.empty()) hb += ",\"error\":" + jq(err);
        hb += "}";
    }
    hb += std::string(",\"vision\":") + (ready && info.vision ? "true" : "false");
    hb += std::string(",\"workspace\":") + (store && !(closed & guard::F_Chats) ? "true" : "false");
    if (ready) hb += ",\"context_length\":" + std::to_string(info.context_length);
    hb += ",\"version\":" + (ready ? version_final : opt.version_json);
    hb += std::string(",\"features\":{\"tokenize\":") + (gen.can_tokenize() ? "true" : "false") + ",\"sessions\":" + (gen.can_sessions() && remote::feature_open("sessions", closed) ? "true" : "false") +
          ",\"prompt_cache\":" + (gen.can_prompt_cache() && remote::feature_open("prompt_cache", closed) ? "true" : "false");
    for (const auto& f : hooks::features()) {
        if (f.first == "tokenize" || f.first == "sessions" || f.first == "prompt_cache") continue;
        hb += ",";
        json_quote(hb, f.first);
        hb += remote::feature_open(f.first, closed) && f.second && f.second() ? ":true" : ":false";
    }
    hb += "}";
    for (const auto& h : hooks::health()) {
        std::string m = h ? h() : std::string();
        if (!m.empty() && remote::health_member_open(m.substr(1, m.find('"', 1) - 1), closed)) hb += "," + m;
    }
    std::string extra = opt.health_extra ? opt.health_extra() : std::string();
    if (!extra.empty()) hb += ",\"engine\":" + extra;
    if (opt.door.open) hb += ",\"access\":" + remote::access_json(opt.door, who.remote);
    hb += "}";
    ex.respond(200, "application/json", hb, {{"Cache-Control", "no-store"}});
}

// ---- GET /metrics (A15): Prometheus text format 0.0.4; atomics and the hooks only, also while loading
void ApiServer::Impl::metrics(http::Exchange& ex) {
    std::string o;
    auto head = [&](const char* name, const char* type, const char* help) { o += strf("# HELP %s %s\n# TYPE %s %s\n", name, help, name, type); };
    auto one = [&](const char* name, const char* type, const char* help, unsigned long long v) { head(name, type, help); o += strf("%s %llu\n", name, v); };
    head("nc_requests_total", "counter", "Chat requests by outcome");
    o += strf("nc_requests_total{outcome=\"completed\"} %llu\nnc_requests_total{outcome=\"cancelled\"} %llu\n"
              "nc_requests_total{outcome=\"rejected_busy\"} %llu\nnc_requests_total{outcome=\"errors\"} %llu\n",
              n_done.load(), n_cancel.load(), n_busy.load(), n_err.load());
    one("nc_prompt_tokens_total", "counter", "Prompt tokens of the jobs that ended, cached ones included", t_prompt);
    one("nc_cached_tokens_total", "counter", "Prompt tokens that were already in the state", t_cached);
    one("nc_generated_tokens_total", "counter", "Generated tokens, reasoning included", t_gen);
    one("nc_reasoning_tokens_total", "counter", "Generated reasoning tokens", t_reason);
    one("nc_prompt_cache_hits_total", "counter", "Answers that started from a state of the on-disk prompt cache", n_pc_hits);
    if (opt.metrics_extra) o += opt.metrics_extra();
    int q, held = 0;
    bool busy;
    {
        std::lock_guard<std::mutex> g(qm);
        q = (int)queue.size();
        busy = current != nullptr;
        if (busy) held = current->c_cached + current->c_ingested + current->c_generated;      // of the running job
    }
    const bool ready = is_ready();
    if (held == 0 && ready) held = gen.context_tokens();
    one("nc_busy", "gauge", "1 while a job runs", busy ? 1 : 0);
    one("nc_queue_depth", "gauge", "Jobs waiting", (unsigned long long)q);
    one("nc_context_tokens", "gauge", "Tokens of the conversation the engine holds", (unsigned long long)std::max(held, 0));
    head("nc_uptime_seconds", "gauge", "Seconds since the server started");
    o += strf("nc_uptime_seconds %.1f\n", std::chrono::duration<double>(Clock::now() - t_created).count());
    std::string ver, com;
    const std::string& vj = ready ? version_final : opt.version_json;
    if (json_validate(vj).empty()) {
        const Json v = Json::parse(vj.data(), vj.size());
        if (const Json* x = v.is_object() ? v.find("version") : nullptr; x && x->is_string()) ver = x->as_string();
        if (const Json* x = v.is_object() ? v.find("commit") : nullptr; x && x->is_string()) com = x->as_string();
    }
    auto label = [](const std::string& s) {
        std::string r;
        for (char c : s) {
            if (c == '\\' || c == '"') r += '\\';
            if (c == '\n') r += "\\n"; else r += c;
        }
        return r;
    };
    head("nc_info", "gauge", "The running build");
    o += "nc_info{version=\"" + label(ver) + "\",commit=\"" + label(com) + "\",system_fingerprint=\"" + label(fingerprint()) + "\"} 1\n";
    for (const auto& h : hooks::metrics()) if (h) o += h();
    ex.respond(200, "text/plain; version=0.0.4; charset=utf-8", o, {{"Cache-Control", "no-store"}});
}

// ---- the end of a job (A15)
void ApiServer::Impl::record(const std::string& id, const char* kind, const char* outcome, int sent, const std::string& code, const Job* j, const ChatRequest* r,
                             const Usage* u, const char* finish, const std::string* text) {
    int prompt = 0, cached = 0, fed = 0, generated = 0, reasoning = 0;
    if (u) {
        prompt = fed = u->prompt_tokens;
        cached = u->cached_tokens;
        generated = u->completion_tokens;
        reasoning = u->reasoning_tokens;
        if (u->prompt_cache_hit) n_pc_hits++;
    } else if (j) {
        prompt = j->c_prompt;
        cached = j->c_cached;
        fed = cached + j->c_ingested;
        generated = j->c_generated;
        reasoning = j->c_reasoning;
    }
    t_prompt += (unsigned long long)std::max(fed, 0);
    t_cached += (unsigned long long)std::max(cached, 0);
    t_gen += (unsigned long long)std::max(generated, 0);
    t_reason += (unsigned long long)std::max(reasoning, 0);
    if (!opt.request_log || (r && r->incognito)) return;
    auto str = [](const std::string& s) { return s.empty() ? std::string("null") : jq(s); };
    auto num = [](const char* f, double v) { return v >= 0 && std::isfinite(v) ? strf(f, v) : std::string("null"); };
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::string o = strf("{\"ts\":%.3f", (double)now / 1e3);
    o += ",\"id\":" + jq(id) + ",\"kind\":\"" + kind + "\",\"outcome\":\"" + outcome + strf("\",\"status\":%d", sent);
    if (!code.empty()) o += ",\"code\":" + jq(code);
    o += ",\"finish_reason\":" + (finish ? jq(finish) : std::string("null"));
    o += strf(",\"prompt_tokens\":%d,\"cached_tokens\":%d,\"completion_tokens\":%d,\"reasoning_tokens\":%d", prompt, cached, generated, reasoning);
    o += ",\"prompt_ms\":" + num("%.1f", u ? u->prompt_ms : -1) + ",\"generation_ms\":" + num("%.1f", u ? u->generation_ms : -1) +
         ",\"tokens_per_second\":" + num("%.2f", u ? u->tokens_per_second : -1);
    o += ",\"effort\":" + (r ? str(r->reasoning_effort) : std::string("null")) + ",\"seed\":" +
         (r ? std::to_string((long long)(u && u->seed_known ? u->seed_used : r->seed)) : std::string("null"));
    o += ",\"prompt_ids_hash\":" + str(u ? u->prompt_ids_hash : std::string()) + ",\"output_ids_hash\":" + str(u ? u->output_ids_hash : std::string()) +
         ",\"system_fingerprint\":" + str(fingerprint());
    if (r && !r->conversation.empty()) o += ",\"conversation\":" + jq(r->conversation);
    if (opt.log_content && r) {
        o += ",\"messages\":";
        messages_json(o, r->messages);
        o += ",\"content\":" + (text ? jq(*text) : std::string("null"));
    }
    opt.request_log(o + "}");
}

// Who is on this computer was decided by remote::visitor(): with --host set to the address of a network card, a script of this
// computer that has the token comes from that address, not from a loopback one.
bool ApiServer::Impl::on_this_machine(const http::Request& rq, const Who& who) const {
    return !who.remote && (opt.door.open || peer_is_local(rq.peer));
}

// ---- /api/admin/* (A16)
void ApiServer::Impl::admin(http::Request& rq, http::Exchange& ex, const Who& who) {
    Json b;
    if (!read_json_body(rq, ex, b, false)) return;
    if (!b.is_object()) return send_error(ex, 400, "the request body must be a JSON object");
    if (rq.path == "/api/admin/shutdown") {
        if (!on_this_machine(rq, who)) return send_error(ex, 403, "only a client on this machine can stop the server", "", "forbidden");
        if (!opt.on_shutdown) return send_error(ex, 501, "this server cannot be stopped through the API", "", "not_implemented");
        log(rq.peer + " POST /api/admin/shutdown: stopping");
        ex.close_after();
        ex.respond(202, "application/json", "{\"stopping\":true}", {{"Cache-Control", "no-store"}});
        opt.on_shutdown();
        return;
    }
    if (!hooks::vram_ctl()) return send_error(ex, 501, "this build has no game mode", "", "not_implemented");
    const Json* m = b.find("mode");
    const std::string mode = m && m->is_string() ? m->as_string() : std::string();
    if (mode != "normal" && mode != "reduced" && mode != "freed") return send_error(ex, 400, "'mode' must be \"normal\", \"reduced\" or \"freed\"", "mode");
    double gb = 0;
    if (mode == "reduced") {
        const Json* g = b.find("vram_gb");
        if (g && g->is_number()) gb = g->is_int() ? (double)g->as_i64() : g->as_double();
        if (!(gb > 0 && gb <= 1024)) return send_error(ex, 400, "'vram_gb' must be a number above 0 with mode \"reduced\"", "vram_gb");
    }
    run_job(rq, ex, "vram", [mode, gb](TokenSink&, ApiReply& a) {
        const std::string e = hooks::vram_ctl()(mode, gb);
        if (!e.empty()) return a.fail(409, e, "vram_mode_failed", "mode");
        const std::string v = health_member("vram");
        a.body = "{\"vram\":" + (v.empty() ? "{\"mode\":\"" + mode + "\"}" : v) + "}";
    });
}

// hooks::request_vram(): the next job of the engine, in place of an earlier one that has not started
void ApiServer::Impl::queue_vram(const std::string& mode, double gb) {
    auto job = std::make_shared<Job>();
    job->req.id = "job-" + hex24(++id_counter);
    job->kind = "vram";
    job->detached = true;
    job->created = (long long)std::time(nullptr);
    job->peer = "engine";
    job->work = [this, mode, gb](Job& j) {
        const std::string e = hooks::vram_ctl() ? hooks::vram_ctl()(mode, gb) : std::string("this build has no game mode");
        log(strf("%s memory mode %s%s%s", j.req.id.c_str(), mode.c_str(), e.empty() ? "" : ": ", e.c_str()));
        record(j.req.id, "vram", e.empty() ? "completed" : "errors", e.empty() ? 200 : 409, e.empty() ? "" : "vram_mode_failed", &j);
        j.finish(FinishReason::Stop, Usage());
    };
    {
        std::lock_guard<std::mutex> g(qm);
        if (stopping) return;
        queue.erase(std::remove_if(queue.begin(), queue.end(), [](const std::shared_ptr<Job>& j) { return j->detached && j->kind == "vram"; }), queue.end());
        queue.push_front(job);
        yield_low();
    }
    qcv.notify_all();
}

// privacy.h: the engine forgets the conversation it holds in memory when `match` accepts it. "" = done or not held, else
// why it is not done yet (it still happens, when the running answer ends).
std::string ApiServer::Impl::drop_state(Generator::StateMatch match) {
    if (!is_ready()) return "";
    gen.drop_waiting(match);
    auto job = std::make_shared<Job>();
    job->req.id = "job-" + hex24(++id_counter);
    job->kind = "state_drop";
    job->detached = true;
    job->created = (long long)std::time(nullptr);
    job->peer = "engine";
    job->work = [this, match](Job& j) { gen.drop_state_if(match); j.finish(FinishReason::Stop, Usage()); };
    {
        std::lock_guard<std::mutex> g(qm);
        if (stopping) return "";
        // held now, or about to be: by the chat that runs or by one that waits (what another kind of job leaves is not known here)
        auto may_hold = [&](const Job& j) {
            if (j.kind != "chat") return true;
            SavedConv c;
            c.msgs = j.req.messages;
            c.conv_id = j.req.conversation;
            return match(c, j.req.incognito);
        };
        if (!(current && may_hold(*current)) && std::none_of(queue.begin(), queue.end(), [&](const std::shared_ptr<Job>& j) { return may_hold(*j); }) && !gen.state_matches(match)) return "";
        queue.push_front(job);
        yield_low();
    }
    qcv.notify_all();
    std::unique_lock<std::mutex> lk(job->m);
    return job->cv.wait_for(lk, std::chrono::seconds(4), [&] { return job->closed; }) ? "" : "an answer is running: the engine drops it when that answer ends";
}

// ---- POST /v1/tokenize (A5): on this I/O thread, never waits for a generation
void ApiServer::Impl::tokenize(http::Request& rq, http::Exchange& ex) {
    Json root;
    if (!read_json_body(rq, ex, root, false)) return;
    if (!root.is_object()) return send_error(ex, 400, "the request body must be a JSON object");
    if (!gen.can_tokenize()) return send_error(ex, 501, "this server has no tokenizer", "", "not_implemented");
    auto present = [&](const char* k) -> const Json* { const Json* v = root.find(k); return (v && !v->is_null()) ? v : nullptr; };
    const Json* text = present("text");
    const Json* texts = present("texts");
    const Json* msgs = present("messages");
    if ((text ? 1 : 0) + (texts ? 1 : 0) + (msgs ? 1 : 0) != 1)
        return send_error(ex, 400, "give exactly one of 'text', 'texts' or 'messages'");
    bool return_ids = false;
    if (const Json* v = present("return_ids")) {
        if (!v->is_bool()) return send_error(ex, 400, "'return_ids' must be a boolean", "return_ids");
        return_ids = v->as_bool();
    }
    auto ids_json = [](std::string& o, const std::vector<int>& ids) {
        o += ",\"ids\":[";
        for (size_t i = 0; i < ids.size(); i++) { if (i) o += ','; o += std::to_string(ids[i]); }
        o += "]";
    };
    std::vector<int> ids;
    if (text) {
        if (!text->is_string()) return send_error(ex, 400, "'text' must be a string", "text");
        gen.count_text(text->as_string(), ids);
        std::string o = "{\"object\":\"tokenize\",\"count\":" + std::to_string(ids.size());
        if (return_ids) ids_json(o, ids);
        return (void)ex.respond(200, "application/json", o + "}");
    }
    if (texts) {
        if (!texts->is_array() || texts->size() > 4096) return send_error(ex, 400, "'texts' must be an array of at most 4096 strings", "texts");
        std::string o = "{\"object\":\"tokenize\",\"counts\":[";
        for (size_t i = 0; i < texts->size(); i++) {
            const Json& t = texts->at(i);
            if (!t.is_string()) return send_error(ex, 400, strf("texts[%zu] must be a string", i), "texts");
            gen.count_text(t.as_string(), ids);
            if (i) o += ',';
            o += std::to_string(ids.size());
        }
        return (void)ex.respond(200, "application/json", o + "]}");
    }
    ChatRequest req;
    bool iu = false;
    BadParam bad;
    if (!parse_chat(root, req, iu, bad)) return send_error(ex, 400, bad.msg, bad.param, bad.code);
    root = Json();
    std::string why = gen.check(req);
    if (!why.empty()) return send_error(ex, 400, why, "messages", "invalid_conversation");
    TokenCount tc;
    why = gen.count_chat(req, tc);
    if (!why.empty()) return send_error(ex, 400, why, "messages");
    std::string o = "{\"object\":\"tokenize\",\"count\":" + std::to_string(tc.ids.size()) + ",\"context_length\":" + std::to_string(info.context_length) +
                    ",\"reusable_tokens\":" + std::to_string(tc.reusable_tokens) + ",\"cache_hit_tokens\":" + std::to_string(tc.cache_hit_tokens) +
                    strf(",\"breakdown\":{\"header\":%d,\"tools\":%d,\"system\":%d,\"messages\":[", tc.parts.header, tc.parts.tools, tc.parts.system);
    for (size_t i = 0; i < tc.parts.messages.size(); i++) {
        const PromptCounts::Msg& m = tc.parts.messages[i];
        if (i) o += ',';
        o += strf("{\"index\":%d,\"role\":", m.index);
        json_quote(o, m.role);
        o += strf(",\"tokens\":%d,\"reasoning_tokens\":%d,\"image_tokens\":%d}", m.tokens, m.reasoning_tokens, m.image_tokens);
    }
    o += "]}";
    if (return_ids) ids_json(o, tc.ids);
    ex.respond(200, "application/json", o + "}");
}

// ---- POST /v1/detokenize (A5)
void ApiServer::Impl::detokenize(http::Request& rq, http::Exchange& ex) {
    Json root;
    if (!read_json_body(rq, ex, root, false)) return;
    if (!root.is_object()) return send_error(ex, 400, "the request body must be a JSON object");
    if (!gen.can_tokenize()) return send_error(ex, 501, "this server has no tokenizer", "", "not_implemented");
    const Json* v = root.find("ids");
    if (!v || !v->is_array()) return send_error(ex, 400, "'ids' must be an array of token ids", "ids");
    bool keep = false;
    if (const Json* k = root.find("keep_special"); k && !k->is_null()) {
        if (!k->is_bool()) return send_error(ex, 400, "'keep_special' must be a boolean", "keep_special");
        keep = k->as_bool();
    }
    const int nv = gen.vocab_size();
    std::vector<int> ids;
    ids.reserve(v->size());
    for (size_t i = 0; i < v->size(); i++) {
        const Json& x = v->at(i);
        if (!x.is_int() || x.as_i64() < 0 || x.as_i64() >= nv)
            return send_error(ex, 400, strf("ids[%zu] is not a token id (0 .. %d)", i, nv - 1), "ids");
        ids.push_back((int)x.as_i64());
    }
    std::string o = "{\"object\":\"detokenize\",\"text\":";
    json_quote(o, gen.detokenize(ids, keep));
    ex.respond(200, "application/json", o + "}");
}

// ---- GET /v1/requests (A3): the running job (position 0) and the queue (1..); atomics only, no wait on the engine
void ApiServer::Impl::list_requests(http::Exchange& ex) {
    static const char* const kState[] = {"queued", "ingesting", "generating", "running"};
    std::string o = "{\"object\":\"list\",\"data\":[";
    {
        std::lock_guard<std::mutex> g(qm);
        int pos = 0;
        auto one = [&](const Job& j, int position) {
            if (position > 0 || pos > 0) o += ',';
            pos++;
            int st = position == 0 ? j.state.load(std::memory_order_relaxed) : 0;
            if (st < 0 || st > 3) st = 0;
            o += "{\"id\":" + jq(j.req.id) + ",\"kind\":" + jq(j.kind) + ",\"state\":\"" + kState[st] + "\"" +
                 strf(",\"position\":%d,\"created\":%lld,\"prompt_tokens\":%d,\"cached_tokens\":%d,\"ingested_tokens\":%d,"
                      "\"generated_tokens\":%d,\"reasoning_tokens\":%d}",
                      position, j.created, j.c_prompt.load(std::memory_order_relaxed), j.c_cached.load(std::memory_order_relaxed),
                      j.c_ingested.load(std::memory_order_relaxed), j.c_generated.load(std::memory_order_relaxed),
                      j.c_reasoning.load(std::memory_order_relaxed));
        };
        if (current && !current->cancel) one(*current, 0);
        int k = 1;
        for (const auto& j : queue) one(*j, k++);
    }
    ex.respond(200, "application/json", o + "]}", {{"Cache-Control", "no-store"}});
}

// ---- POST /v1/requests/<id>/cancel (A3)
void ApiServer::Impl::cancel_request(const std::string& id, http::Request& rq, http::Exchange& ex, const Who& who) {
    Json body;
    if (!read_json_body(rq, ex, body, true)) return;
    std::shared_ptr<Job> hit;
    {
        std::lock_guard<std::mutex> g(qm);
        const bool foreign = who.remote && ((current && current->req.id == id && !current->remote) ||
                                            std::any_of(queue.begin(), queue.end(), [&](const std::shared_ptr<Job>& j) { return j->req.id == id && !j->remote; }));
        if (foreign) {}
        else if (current && current->req.id == id && !current->cancel && !current->is_closed()) hit = current;
        else {
            auto it = std::find_if(queue.begin(), queue.end(), [&](const std::shared_ptr<Job>& j) { return j->req.id == id; });
            if (it != queue.end()) { hit = *it; queue.erase(it); }
        }
        if (hit) { hit->api_cancel = true; hit->cancel = true; }
    }
    if (!hit) return send_error(ex, 404, "no running or queued request with this id", "id", "not_found");
    hit->cv.notify_all();
    log(strf("%s cancelled by POST /v1/requests/.../cancel", id.c_str()));
    ex.respond(200, "application/json", "{\"id\":" + jq(id) + ",\"cancelled\":true}", {{"X-Request-Id", id}});
}

const char* effort_level(std::string_view name) {
    static constexpr std::pair<std::string_view, const char*> kNames[] = {
        {"low", "low"}, {"high", "high"}, {"max", "max"}, {"none", "low"}, {"minimal", "low"}, {"medium", "high"}, {"xhigh", "max"}};
    for (const auto& n : kNames) if (n.first == name) return n.second;
    return "";
}

void join_user(ChatMessage& m, ChatMessage&& next) {
    if (m.parts.empty() && next.parts.empty()) {
        if (!m.content.empty() && !next.content.empty()) m.content += "\n\n";
        m.content += next.content;
        return;
    }
    auto as_parts = [](ChatMessage& x) {
        if (!x.parts.empty() || x.content.empty()) return;
        ContentPart t;
        t.kind = ContentPart::TEXT;
        t.text = x.content;
        x.parts.push_back(std::move(t));
    };
    as_parts(m);
    as_parts(next);
    size_t k = 0;
    while (k < next.parts.size() && next.parts[k].kind == ContentPart::TEXT && next.parts[k].text.empty()) k++;
    while (!m.parts.empty() && m.parts.back().kind == ContentPart::TEXT && m.parts.back().text.empty()) m.parts.pop_back();
    if (k < next.parts.size() && !m.parts.empty() && m.parts.back().kind == ContentPart::TEXT && next.parts[k].kind == ContentPart::TEXT)
        m.parts.back().text += "\n\n" + next.parts[k++].text;
    for (; k < next.parts.size(); k++) m.parts.push_back(std::move(next.parts[k]));
    // with parts, `content` only serves to compare messages: the texts joined as parse_chat and sessions.cpp do it
    m.content.clear();
    bool any = false;
    for (const ContentPart& p : m.parts)
        if (p.kind == ContentPart::TEXT) { if (any) m.content += "\n"; m.content += p.text; any = true; }
}

// ---- request body -> ChatRequest
bool ApiServer::Impl::parse_chat(const Json& j, ChatRequest& r, bool& include_usage, BadParam& bad) {
    auto B = [&](const std::string& m, const std::string& p, const std::string& code = "") { bad = {m, p, code}; return false; };
    if (!j.is_object()) return B("the request body must be a JSON object", "");
    auto present = [&](const char* k) -> const Json* { const Json* v = j.find(k); return (v && !v->is_null()) ? v : nullptr; };
    // model: informative (single-model server)
    if (const Json* v = present("model"); v && !v->is_string()) return B("'model' must be a string", "model");
    // messages
    const Json* ms = j.find("messages");
    if (!ms || !ms->is_array() || ms->size() == 0) return B("'messages' must be a non-empty array", "messages");
    int n_imgs_req = 0;      // images in the whole request: the encoded-image cache holds 16
    for (size_t i = 0; i < ms->size(); i++) {
        const Json& m = ms->at(i);
        std::string p = "messages[" + std::to_string(i) + "]";
        if (!m.is_object()) return B(p + " must be an object", p);
        const Json* role = m.find("role");
        if (!role || !role->is_string()) return B(p + ".role must be a string", p + ".role");
        ChatMessage cm;
        cm.index = (int)i;
        cm.role = role->as_string();
        if (cm.role == "developer") cm.role = "system";
        if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool")
            return B(p + ".role '" + api_utf8_sanitize(cm.role.substr(0, 40)) + "' is not supported (system, user, assistant, tool)", p + ".role");
        if (cm.role == "system" && i != 0)
            return B(p + ": a system message is only allowed as the first message: the model has no place for a later one. Put its text into the first "
                     "system message, or send it as a user message", p + ".role");
        if (cm.role == "tool") {
            // A6: after an assistant message with tool calls, or after another tool message
            const ChatMessage* prev = r.messages.empty() ? nullptr : &r.messages.back();
            if (!prev || !(prev->role == "tool" || (prev->role == "assistant" && !prev->tool_calls.empty())))
                return B(p + ": a tool message must follow an assistant message with tool_calls or another tool message", p, "invalid_conversation");
            for (const char* k : {"tool_call_id", "name"})
                if (const Json* v = m.find(k); v && !v->is_null() && !v->is_string())
                    return B(p + "." + k + " must be a string", p + "." + k, "invalid_tools");
        }
        const Json* c = m.find("content");
        if (!c || c->is_null()) {
            if (cm.role != "assistant" && cm.role != "tool") return B(p + ".content is required", p + ".content");
        } else if (c->is_string()) {
            cm.content = c->as_string();
        } else if (c->is_array()) {
            bool has_img = false;
            int n_imgs = 0;
            std::vector<ContentPart> parts;
            parts.reserve(c->size());
            bool any_text = false;
            for (size_t k = 0; k < c->size(); k++) {
                const Json& part = c->at(k);
                std::string pp = p + ".content[" + std::to_string(k) + "]";
                const Json* ty = part.is_object() ? part.find("type") : nullptr;
                if (!ty || !ty->is_string())
                    return B(pp + " must be an object with a string 'type' (only text" + (info.vision ? " and image_url" : "") + ")", pp);
                const std::string& ts = ty->as_string();
                if (ts == "text") {
                    const Json* tx = part.find("text");
                    if (!tx || !tx->is_string()) return B(pp + " must have a string 'text'", pp);
                    if (any_text) cm.content += "\n";
                    cm.content += tx->as_string();
                    any_text = true;
                    ContentPart cp;
                    cp.kind = ContentPart::TEXT;
                    cp.text = tx->as_string();
                    parts.push_back(std::move(cp));
                } else if (ts == "image_url") {
                    if (!info.vision)
                        return B(pp + " must be {\"type\":\"text\",\"text\":...} (only text is supported by this model)", pp);
                    if (cm.role != "user")
                        return B(pp + ": image_url parts are only allowed in user messages", pp);
                    if (++n_imgs > 16)
                        return B(pp + ": at most 16 images per message are supported", pp);
                    if (++n_imgs_req > 16)
                        return B(pp + ": at most 16 images per request are supported", pp);
                    const Json* iu = part.find("image_url");
                    const Json* url = (iu && iu->is_object()) ? iu->find("url") : (iu && iu->is_string() ? iu : nullptr);
                    if (!url || !url->is_string())
                        return B(pp + ".image_url must be {\"url\":\"data:image/...;base64,...\"}", pp);
                    std::string mime, derr;
                    std::vector<u8> bytes;
                    if (!vision::parse_data_url(url->as_string(), mime, bytes, &derr))
                        return B(pp + ".image_url.url: " + derr, pp);
                    if (bytes.size() > ((size_t)24 << 20))
                        return B(pp + ": image exceeds 24 MB limit", pp);
                    ContentPart cp;
                    cp.kind = ContentPart::IMAGE;
                    cp.mime = std::move(mime);
                    cp.hash = vision::content_hash64(bytes.data(), bytes.size());
                    cp.image = std::move(bytes);
                    parts.push_back(std::move(cp));
                    has_img = true;
                } else {
                    return B(pp + " must be {\"type\":\"text\",\"text\":...}" +
                             (info.vision ? " or {\"type\":\"image_url\",\"image_url\":{\"url\":...}}" : " (only text is supported)"), pp);
                }
            }
            if (has_img) cm.parts = std::move(parts);
        } else {
            return B(p + ".content must be a string, an array of text parts or null", p + ".content");
        }
        for (const char* rk : {"reasoning_content", "reasoning"}) {
            const Json* rc = m.find(rk);
            if (!rc || rc->is_null()) continue;
            if (cm.role != "assistant") return B(p + "." + rk + " is only allowed on assistant messages", p + "." + rk);
            if (!rc->is_string()) return B(p + "." + rk + " must be a string", p + "." + rk);
            cm.reasoning = rc->as_string();
        }
        if (const Json* tc = m.find("tool_calls"); tc && !tc->is_null()) {
            const std::string tp = p + ".tool_calls";
            if (cm.role != "assistant") return B(tp + " is only allowed on assistant messages", tp, "invalid_tools");
            if (!tc->is_array()) return B(tp + " must be an array", tp, "invalid_tools");
            for (size_t k = 0; k < tc->size(); k++) {
                const Json& x = tc->at(k);
                const std::string xp = tp + "[" + std::to_string(k) + "]";
                if (!x.is_object()) return B(xp + " must be an object", xp, "invalid_tools");
                if (const Json* t = x.find("type"); t && !t->is_null() && !(t->is_string() && t->as_string() == "function"))
                    return B(xp + ".type must be \"function\"", xp + ".type", "invalid_tools");
                if (const Json* t = x.find("id"); t && !t->is_null() && !t->is_string()) return B(xp + ".id must be a string", xp + ".id", "invalid_tools");
                const Json* f = x.find("function");
                if (!f || !f->is_object()) return B(xp + ".function must be an object", xp + ".function", "invalid_tools");
                const Json* nm = f->find("name");
                if (!nm || !nm->is_string() || strip_space(nm->as_string()).empty())
                    return B(xp + ".function.name must be a non-empty string", xp + ".function.name", "invalid_tools");
                ToolCall call;
                call.name = nm->as_string();
                if (const Json* a = f->find("arguments"); a && !a->is_null()) {
                    if (!a->is_string()) return B(xp + ".function.arguments must be a string (JSON text)", xp + ".function.arguments", "invalid_tools");
                    call.arguments = a->as_string();
                }
                cm.tool_calls.push_back(std::move(call));
            }
        }
        if (cm.role == "user" && !r.messages.empty() && r.messages.back().role == "user") join_user(r.messages.back(), std::move(cm));
        else r.messages.push_back(std::move(cm));
    }
    // sampling
    auto num = [&](const char* k, double lo, double hi, bool lo_open, bool hi_open, float& out) -> bool {
        const Json* v = present(k);
        if (!v) return true;
        if (!v->is_number()) return B(std::string("'") + k + "' must be a number", k);
        double d = v->as_double();
        if (v->is_int()) d = (double)v->as_i64();
        // the range is checked on the float the generator receives: 1e-60 is > 0 as a double and 0 as a float
        float f = std::isfinite(d) && std::fabs(d) < 1e30 ? (float)d : NAN;
        if (!std::isfinite(f) || d < lo || d > hi || (lo_open && (d == lo || f == (float)lo)) || (hi_open && (d == hi || f == (float)hi)))
            return B(strf("'%s' must be in %c%g, %g%c", k, lo_open ? '(' : '[', lo, hi, hi_open ? ')' : ']'), k);
        out = f;
        return true;
    };
    r.temperature = info.default_temperature;
    r.top_p = info.default_top_p;
    r.min_p = info.default_min_p;
    if (!num("temperature", 0, 2, false, false, r.temperature)) return false;
    if (!num("top_p", 0, 1, true, false, r.top_p)) return false;
    if (!num("min_p", 0, 1, false, true, r.min_p)) return false;
    if (const Json* v = present("top_k")) {
        if (!v->is_int() || v->as_i64() < 0 || v->as_i64() > (1 << 30)) return B("'top_k' must be an integer >= 0", "top_k");
        r.top_k = (int)v->as_i64();
    }
    if (const Json* v = present("seed")) {
        if (!v->is_int()) return B("'seed' must be an integer", "seed");
        r.has_seed = true;
        r.seed = (unsigned long long)v->as_i64();
    }
    // length
    int cap = opt.max_tokens_cap > 0 ? opt.max_tokens_cap : info.context_length;
    if (cap < 1) cap = 1;
    long long mt = info.default_max_tokens;
    bool mt_given = false;
    for (const char* k : {"max_completion_tokens", "max_tokens"}) {
        const Json* v = present(k);
        if (!v) continue;
        if (!v->is_int() || v->as_i64() < 1) return B(std::string("'") + k + "' must be an integer >= 1", k);
        if (!mt_given) mt = v->as_i64();
        mt_given = true;
    }
    r.max_tokens = (int)std::min<long long>(std::max<long long>(mt, 1), cap);
    // effort
    r.reasoning_effort = info.default_effort;
    if (const Json* v = present("reasoning_effort")) {
        const std::string sent = v->is_string() ? v->as_string() : std::string(), used = effort_level(sent);
        if (used.empty())
            return B("'reasoning_effort' must be \"low\", \"high\" or \"max\" (\"none\" and \"minimal\" count as low, \"medium\" as high, \"xhigh\" as max)",
                     "reasoning_effort");
        if (used != sent) r.effort_sent = sent;
        r.reasoning_effort = used;
    }
    // streaming
    if (const Json* v = present("stream")) {
        if (!v->is_bool()) return B("'stream' must be a boolean", "stream");
        r.stream = v->as_bool();
    }
    if (const Json* v = present("stream_options")) {
        if (!v->is_object()) return B("'stream_options' must be an object", "stream_options");
        if (const Json* u = v->find("include_usage"); u && !u->is_null()) {
            if (!u->is_bool()) return B("'stream_options.include_usage' must be a boolean", "stream_options.include_usage");
            include_usage = u->as_bool();
        }
        if (const Json* u = v->find("include_progress"); u && !u->is_null()) {
            if (!u->is_bool()) return B("'stream_options.include_progress' must be a boolean", "stream_options.include_progress");
            r.include_progress = u->as_bool();
        }
    }
    // neutral-only parameters
    if (const Json* v = present("n"); v && !(v->is_int() && v->as_i64() == 1)) return B("only n = 1 is supported", "n");
    // A7 stop strings ("" alone, [] and null: none, as in 1.1.0)
    if (const Json* v = present("stop")) {
        if (v->is_string()) { if (!v->as_string().empty()) r.stop.push_back(v->as_string()); }
        else if (v->is_array()) {
            if (v->size() > 4) return B("'stop' takes at most 4 strings", "stop");
            for (size_t k = 0; k < v->size(); k++) {
                const Json& s = v->at(k);
                if (!s.is_string() || s.as_string().empty() || s.as_string().size() > 256)
                    return B("each 'stop' entry must be a string of 1 to 256 bytes", "stop");
                r.stop.push_back(s.as_string());
            }
        } else return B("'stop' must be a string or an array of strings", "stop");
        for (const std::string& s : r.stop)
            if (s.size() > 256) return B("each 'stop' entry must be a string of 1 to 256 bytes", "stop");
    }
    // A9 penalties and logit_bias (opt-in)
    if (!num("presence_penalty", -2, 2, false, false, r.presence_penalty)) return false;
    if (!num("frequency_penalty", -2, 2, false, false, r.frequency_penalty)) return false;
    if (const Json* v = present("logit_bias")) {
        if (!v->is_object()) return B("'logit_bias' must be an object {\"<token id>\": bias}", "logit_bias");
        if (v->size() > 1024) return B("'logit_bias' takes at most 1024 entries", "logit_bias");
        const int vocab = gen.vocab_size();
        for (size_t k = 0; k < v->size(); k++) {
            const std::string& key = v->keys[k];
            bool digits = !key.empty() && key.size() <= 9;
            for (char c : key) digits = digits && c >= '0' && c <= '9';
            const long long id = digits ? std::stoll(key) : -1;
            if (id < 0 || (vocab > 0 && id >= vocab))
                return B("logit_bias key '" + key + "' is not a token id" + (vocab > 0 ? strf(" in [0, %d)", vocab) : std::string()), "logit_bias");
            const Json& b = v->items[k];
            if (!b.is_number()) return B("logit_bias values must be numbers in [-100, 100]", "logit_bias");
            const double d = b.is_int() ? (double)b.as_i64() : b.as_double();
            if (!(d >= -100.0 && d <= 100.0)) return B("logit_bias values must be numbers in [-100, 100]", "logit_bias");
            if ((float)d != 0.0f) r.logit_bias.push_back({(int)id, (float)d});
        }
    }
    // A8 logprobs
    if (const Json* v = present("logprobs")) {
        if (!v->is_bool()) return B("'logprobs' must be a boolean", "logprobs");
        r.logprobs = v->as_bool();
    }
    if (const Json* v = present("top_logprobs")) {
        if (!v->is_int() || v->as_i64() < 0 || v->as_i64() > 20) return B("'top_logprobs' must be an integer in [0, 20]", "top_logprobs");
        r.top_logprobs = (int)v->as_i64();
        if (r.top_logprobs > 0 && !r.logprobs) return B("'top_logprobs' needs 'logprobs': true", "top_logprobs");
    }
    // A10 thinking budget, include_reasoning
    if (const Json* v = present("max_reasoning_tokens")) {
        if (!v->is_int() || v->as_i64() < 1 || v->as_i64() > (1 << 30)) return B("'max_reasoning_tokens' must be an integer >= 1", "max_reasoning_tokens");
        r.max_reasoning_tokens = (int)v->as_i64();
    }
    if (const Json* v = present("include_reasoning")) {
        if (!v->is_bool()) return B("'include_reasoning' must be a boolean", "include_reasoning");
        r.include_reasoning = v->as_bool();
    }
    // A11 continue: the last message is the partial answer ("continue_final_message": the name of vLLM and llama.cpp)
    for (const char* k : {"continue_final_message", "continue"}) {
        const Json* v = present(k);
        if (!v) continue;
        const std::string q = std::string("'") + k + "'";
        if (!v->is_bool()) return B(q + " must be a boolean", k);
        r.cont = v->as_bool();
        if (r.cont && r.messages.back().role != "assistant")
            return B(q + ": true needs an assistant message (the partial answer) as the last message", k);
        if (r.cont && !r.messages.back().tool_calls.empty())
            return B(q + " of an answer with tool calls is not supported", k, "not_supported");
    }
    // A13 / A14
    if (const Json* v = present("session")) {
        if (!v->is_string() || !gen.session_name_ok(v->as_string()))
            return B(gen.can_sessions() ? "'session' must be the name of a snapshot (A-Z a-z 0-9 . _ -, at most 64 characters)"
                                        : "this server has no snapshots", "session", gen.can_sessions() ? "" : "not_supported");
        r.session = v->as_string();
    }
    if (const Json* v = present("save_prompt_state")) {
        if (!v->is_bool()) return B("'save_prompt_state' must be a boolean", "save_prompt_state");
        r.save_prompt_state = v->as_bool();
    }
    if (const Json* v = present("incognito")) {
        if (!v->is_bool()) return B("'incognito' must be a boolean", "incognito");
        r.incognito = v->as_bool();
    }
    if (const Json* v = present("conversation")) {
        if (!v->is_string() || !WorkspaceStore::valid_id(v->as_string())) return B("'conversation' must match ^[A-Za-z0-9_-]{1,64}$", "conversation");
        r.conversation = v->as_string();
    }
    // the internals API (experimental: an unknown member is an error)
    if (const Json* v = present("internals")) {
        if (!v->is_object()) return B("'internals' must be an object", "internals");
        r.internals.file = !r.stream;
        for (size_t i = 0; i < v->size(); i++) {
            const std::string& k = v->key(i);
            const Json& x = v->at(i);
            if (k == "experts" || k == "attention" || k == "hidden") {
                if (!x.is_bool()) return B("'internals." + k + "' must be a boolean", "internals");
                (k == "experts" ? r.internals.experts : k == "attention" ? r.internals.attention : r.internals.hidden) = x.as_bool();
            } else if (k == "top_logits") {
                if (!x.is_int() || x.as_i64() < 0 || x.as_i64() > 100) return B("'internals.top_logits' must be an integer from 0 to 100", "internals");
                r.internals.top_logits = (int)x.as_i64();
            } else if (k == "output") {
                if (!x.is_string() || (x.as_string() != "stream" && x.as_string() != "file")) return B("'internals.output' must be \"stream\" or \"file\"", "internals");
                if (x.as_string() == "stream" && !r.stream) return B("'internals.output' \"stream\" needs \"stream\": true", "internals");
                r.internals.file = x.as_string() == "file";
            } else return B("unknown member '" + k + "' of 'internals'", "internals");
        }
        if (!r.internals.any()) return B("'internals' records nothing: set experts, attention, hidden or top_logits", "internals");
        if (r.incognito && r.internals.file) return B("an incognito request writes nothing to the disk: 'internals.output' must be \"stream\"", "internals");
    }
    // A12: an unseeded request gets a drawn seed in [0, 2^53) (exact in JavaScript), reported in the recipe
    if (!r.has_seed) {
        const std::string h = hex24(++id_counter);
        r.seed = std::stoull(h.substr(0, 16), nullptr, 16) & ((1ull << 53) - 1);
        r.seed_drawn = true;
    }
    if (const Json* v = present("tools")) {
        std::string te = tools_error(*v);
        if (!te.empty()) return B(te, "tools", "invalid_tools");
        r.tools_json = tools_json_canonical(*v);
    }
    if (const Json* v = present("tool_choice")) {
        if (v->is_string() && v->as_string() == "none") r.tool_choice_none = !r.tools_json.empty();
        else if (v->is_string() && v->as_string() == "auto") {}
        else if ((v->is_string() && v->as_string() == "required") || v->is_object())
            return B("tool_choice \"required\" and a named function are not supported (only \"auto\" and \"none\")", "tool_choice", "not_supported");
        else return B("'tool_choice' must be \"auto\" or \"none\"", "tool_choice");
    }
    if (const Json* v = present("response_format")) {
        const Json* t = v->is_object() ? v->find("type") : nullptr;
        if (!t || !t->is_string() || t->as_string() != "text") return B("only response_format {\"type\":\"text\"} is supported", "response_format");
    }
    return true;
}

static std::string usage_json(const Usage& u) {
    std::string r = strf("{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},"
                         "\"completion_tokens_details\":{\"reasoning_tokens\":%d}",
                         u.prompt_tokens, u.completion_tokens, u.prompt_tokens + u.completion_tokens, u.cached_tokens, u.reasoning_tokens);
    if (!u.engine_json.empty()) r += ",\"engine\":" + u.engine_json;      // the generator's statistics (numbers only)
    return r + "}";
}
static const char* finish_str(FinishReason f) {
    return f == FinishReason::Length ? "length" : f == FinishReason::ToolCalls ? "tool_calls" : "stop";
}
// the shortest decimal text that reads back as the same float (0.7f -> "0.7", not "0.699999988")
static std::string short_float(float f) {
    for (int p = 1; p <= 9; p++) {
        std::string s = strf("%.*g", p, (double)f);
        if ((float)std::strtod(s.c_str(), nullptr) == f) return s;
    }
    return strf("%.9g", (double)f);
}
// The sampling options as members of a chat request that repeats this one (flight recorder): the values as floats, the
// seed as it was used. logprobs is left out: it does not change the tokens.
static std::string params_json(const ChatRequest& r, const Usage* u) {
    std::string o = "{\"reasoning_effort\":" + jq(r.reasoning_effort) + ",\"temperature\":" + short_float(r.temperature) + ",\"top_p\":" + short_float(r.top_p) +
                    ",\"min_p\":" + short_float(r.min_p) + ",\"top_k\":" + std::to_string(r.top_k) + ",\"max_tokens\":" + std::to_string(r.max_tokens) +
                    ",\"seed\":" + std::to_string((long long)(u && u->seed_known ? u->seed_used : r.seed));
    if (r.max_reasoning_tokens > 0) o += ",\"max_reasoning_tokens\":" + std::to_string(r.max_reasoning_tokens);
    if (!r.include_reasoning) o += ",\"include_reasoning\":false";
    if (r.presence_penalty != 0.0f) o += ",\"presence_penalty\":" + short_float(r.presence_penalty);
    if (r.frequency_penalty != 0.0f) o += ",\"frequency_penalty\":" + short_float(r.frequency_penalty);
    if (!r.logit_bias.empty()) {
        o += ",\"logit_bias\":{";
        for (size_t i = 0; i < r.logit_bias.size(); i++) o += (i ? ",\"" : "\"") + std::to_string(r.logit_bias[i].first) + "\":" + short_float(r.logit_bias[i].second);
        o += "}";
    }
    if (!r.stop.empty()) {
        o += ",\"stop\":[";
        for (size_t i = 0; i < r.stop.size(); i++) o += (i ? "," : "") + jq(r.stop[i]);
        o += "]";
    }
    if (r.tool_choice_none) o += ",\"tool_choice\":\"none\"";
    if (r.cont) o += ",\"continue\":true";
    return o + "}";
}

// A12: the answer recipe (top-level "recipe" of the JSON answer and of the final chunk)
static std::string recipe_json(const ChatRequest& r, const Usage& u, const std::string& fingerprint) {
    auto str_or_null = [](const std::string& s) { std::string o; if (s.empty()) o = "null"; else json_quote(o, s); return o; };
    // a seed given by a client is echoed as it was sent (an int64, maybe negative); a drawn one is in [0, 2^53)
    std::string o = "{\"seed\":" + std::to_string((long long)(u.seed_known ? u.seed_used : r.seed));
    o += ",\"temperature\":" + short_float(r.temperature) + ",\"top_p\":" + short_float(r.top_p) + ",\"min_p\":" + short_float(r.min_p) +
         ",\"top_k\":" + std::to_string(r.top_k) + ",\"reasoning_effort\":" + str_or_null(r.reasoning_effort) +
         (r.effort_sent.empty() ? std::string() : ",\"reasoning_effort_sent\":" + str_or_null(r.effort_sent)) + ",\"max_tokens\":" + std::to_string(r.max_tokens) +
         ",\"max_reasoning_tokens\":" + (r.max_reasoning_tokens > 0 ? std::to_string(r.max_reasoning_tokens) : std::string("null"));
    const bool pen = r.presence_penalty != 0.0f || r.frequency_penalty != 0.0f || !r.logit_bias.empty();
    o += std::string(",\"penalties\":") + (pen ? "true" : "false");
    o += ",\"system_fingerprint\":" + str_or_null(fingerprint);
    o += strf(",\"prompt_tokens\":%d,\"cached_tokens\":%d", u.prompt_tokens, u.cached_tokens);
    o += ",\"ingest\":" + str_or_null(u.ingest) + ",\"prompt_ids_hash\":" + str_or_null(u.prompt_ids_hash) +
         ",\"output_ids_hash\":" + str_or_null(u.output_ids_hash);
    const bool repro = u.reproducible >= 0 ? u.reproducible == 1 : (r.temperature == 0.0f || r.has_seed) && u.continue_mode != "rendered";
    o += std::string(",\"reproducible\":") + (repro ? "true" : "false") + "}";
    return o;
}

void ApiServer::Impl::chat(http::Request& rq, http::Exchange& ex, const Who& who) {
    n_chat++;
    // every response of a chat request, errors included, carries its id (A3)
    const std::string rid = new_id();
    auto fail = [&](int status, const std::string& msg, const std::string& param = "", const std::string& code = "",
                    std::vector<http::Header> extra = {}) {
        extra.push_back({"X-Request-Id", rid});
        if (status == 409) extra.push_back({"x-should-retry", "false"});       // the OpenAI libraries send a 409 again: a cancelled request would start anew
        send_error(ex, status, msg, param, code, extra);
    };
    auto job = std::make_shared<Job>();
    bool parsed = false;
    // refused before it was queued
    auto refuse = [&](int status, const std::string& msg, const std::string& param = "", const std::string& code = "") {
        n_err++;
        record(rid, "chat", "errors", status, code, nullptr, parsed ? &job->req : nullptr);
        fail(status, msg, param, code);
    };
    if (!is_ready()) { n_err++; return fail(503, "the model is still loading; retry in a few seconds", "", "model_loading", {{"Retry-After", "2"}}); }
    if (hooks::device_lost().load()) return refuse(503, "the GPU is no longer available; the server is stopping", "", "device_lost");
    // ---- content type
    if (!is_json_type(rq.header("content-type"))) return refuse(415, "Content-Type must be application/json (UTF-8)");
    // ---- JSON
    std::string verr = json_validate(rq.body);
    if (!verr.empty()) return refuse(400, "malformed JSON body: " + verr, "", "invalid_json");
    Json root = Json::parse(rq.body.data(), rq.body.size());
    std::string().swap(rq.body);     // a large prompt is not kept twice while the request waits and runs
    BadParam bad;
    if (!parse_chat(root, job->req, job->include_usage, bad)) return refuse(400, bad.msg, bad.param, bad.code);
    parsed = true;
    if (job->req.internals.any() && !on_this_machine(rq, who))
        return refuse(403, "'internals' is only for programs on this machine", "internals", "local_only");
    if ((!job->req.session.empty() || job->req.save_prompt_state) && (opt.door.closed(who.remote) & guard::F_Snapshots))
        return refuse(403, "closed to other computers: snapshots", job->req.session.empty() ? "save_prompt_state" : "session", "closed_to_remote");
    root = Json();                  // release the DOM (the prompt is now held once, in job->req)
    std::string why = gen.check(job->req);
    if (why.empty()) why = last_error(job->req);
    if (!why.empty()) return refuse(400, why, "messages", "invalid_conversation");
    job->req.id = rid;
    job->created = (long long)std::time(nullptr);
    job->peer = rq.peer;
    job->remote = who.remote;
    // the flight recorder keeps the requests with tools, never an incognito one
    const bool rec = opt.on_step && !job->req.incognito && ((!job->req.tools_json.empty() && !job->req.tool_choice_none) ||
                                     std::any_of(job->req.messages.begin(), job->req.messages.end(), [](const ChatMessage& m) { return m.role == "tool"; }));
    job->req.want_trace = rec;
    // ---- queue
    bool full;
    {
        std::lock_guard<std::mutex> g(qm);
        full = queue_full();
        if (!full) { queue.push_back(job); yield_low(); }
    }
    if (full) {
        n_busy++;
        record(rid, "chat", "rejected_busy", 503, "server_busy", nullptr, &job->req);
        log(strf("%s busy: 503 (queue full)", rq.peer.c_str()));
        return fail(503, "the server is busy (generation queue full); retry later", "", "server_busy", {{"Retry-After", "1"}});
    }
    qcv.notify_all();
    // ---- wait for events while watching the client
    const ChatRequest& r = job->req;
    const std::string fp = fp_member();
    const std::vector<http::Header> rid_h = {{"X-Request-Id", rid}};
    std::string content, reasoning, head;
    struct Call { std::string id, name, args; };
    std::vector<Call> calls;            // tool calls (the arguments only for a non-streaming answer)
    bool started = false, ended = false, client_left = false;
    auto chunk = [&](const std::string& delta, const char* fin, const std::string& extra = std::string(), const std::string& top = std::string()) {
        std::string s = "data: {\"id\":\"" + r.id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job->created) +
                        ",\"model\":" + jq(info.model_id) + fp + ",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":" +
                        (fin ? std::string("\"") + fin + "\"" : std::string("null")) + extra + "}]" + top + "}\n\n";
        return s;
    };
    // A8: logprob entries not yet sent (streaming: with the next delta of their channel; JSON: all at the end)
    std::string lp_pend[2];
    auto lp_member = [&](bool c, bool rs) {      // ",\"logprobs\":{...}" with the pending entries of the channels asked
        std::string m = ",\"logprobs\":{";
        bool any = false;
        if (c) { m += "\"content\":[" + lp_pend[0] + "]"; lp_pend[0].clear(); any = true; }
        if (rs) { m += std::string(any ? "," : "") + "\"reasoning_content\":[" + lp_pend[1] + "]"; lp_pend[1].clear(); }
        return m + "}";
    };
    auto stop_member = [&](const std::string& hit) {
        if (r.stop.empty()) return std::string();
        std::string m = ",\"stop_reason\":";
        if (hit.empty()) m += "null"; else json_quote(m, hit);
        return m;
    };
    auto abandon = [&]() {
        job->cancel = true;
        std::lock_guard<std::mutex> g(qm);
        auto it = std::find(queue.begin(), queue.end(), job);
        if (it != queue.end()) queue.erase(it);
    };
    auto keep = [&](const Usage* u, const char* fin, const std::string& hit) {
        if (!rec) return;
        StepRecord s{r, u, rid, "", "chat", u ? "completed" : "cancelled", content, reasoning, fin ? fin : "", hit, {}, params_json(r, u),
                     is_ready() ? version_final : opt.version_json};
        for (const Call& c : calls) s.calls.push_back({c.id, c.name, c.args});
        opt.on_step(s);
    };
    std::deque<Ev> evs;
    // A long prompt (or a wait in the queue) gives no event for minutes, and many clients give up without a byte: the
    // headers go out after opt.stream_open_ms, then a comment line after every opt.keepalive_ms without output. An error
    // found before the headers keeps its HTTP status; later ones are an error event of the stream.
    const auto t_wait = Clock::now();
    auto t_sent = t_wait;
    auto begin = [&]() {
        t_sent = Clock::now();
        return ex.begin_stream(200, "text/event-stream; charset=utf-8", {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}, {"X-Request-Id", rid}});
    };
    auto last_probe = Clock::now();
    while (!ended) {
        {
            std::unique_lock<std::mutex> lk(job->m);
            job->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return !job->evs.empty(); });
            evs.swap(job->evs);
        }
        // watch the client at least every 50 ms, also while events keep flowing (a non-streaming request sends
        // nothing until the end, so only the probe can see that its client went away)
        if (evs.empty() || Clock::now() - last_probe >= std::chrono::milliseconds(50)) {
            last_probe = Clock::now();
            if (ex.stopping()) {
                abandon();
                n_cancel++;
                record(rid, "chat", "cancelled", ex.streaming() ? 200 : 503, "", job.get(), &r);
                if (!ex.responded()) fail(503, "server shutting down");
                return;
            }
            if (ex.client_gone()) { client_left = true; break; }
        }
        // POST /v1/requests/<id>/cancel, or the GPU is gone (the engine may never answer): whatever is pending is dropped
        const bool lost = !job->api_cancel && evs.empty() && hooks::device_lost().load();
        if (job->api_cancel || lost) {
            const int st = lost ? 503 : 409;
            const char* code = lost ? "device_lost" : "cancelled";
            const char* msg = lost ? "the GPU is no longer available; the server is stopping" : "the request was cancelled (POST /v1/requests/<id>/cancel)";
            if (lost) abandon();
            (lost ? n_err : n_cancel)++;
            log(strf("%s %s %s", r.id.c_str(), job->peer.c_str(), lost ? "failed: the GPU was lost" : "cancelled through the API"));
            record(rid, "chat", lost ? "errors" : "cancelled", ex.streaming() ? 200 : st, code, job.get(), &r);
            keep(nullptr, nullptr, "");
            if (!ex.streaming()) return fail(st, msg, "", code);
            ex.send_chunk("data: " + err_body(msg, err_type(st), "", code) + "\n\ndata: [DONE]\n\n");
            ex.end_stream();
            return;
        }
        if (r.stream && !ex.streaming() && evs.empty() && Clock::now() - t_wait >= std::chrono::milliseconds(opt.stream_open_ms) && !begin()) { client_left = true; break; }
        if (ex.streaming() && Clock::now() - t_sent >= std::chrono::milliseconds(opt.keepalive_ms)) {
            t_sent = Clock::now();
            if (!ex.send_chunk(": keep-alive\n\n")) { client_left = true; break; }
        }
        if (evs.empty()) continue;
        std::string out;     // SSE bytes of this batch
        while (!evs.empty()) {
            Ev e = std::move(evs.front());
            evs.pop_front();
            // merge consecutive deltas of the same kind
            while ((e.k == Ev::CONTENT || e.k == Ev::REASONING || e.k == Ev::ARGS) && !evs.empty() && evs.front().k == e.k &&
                   evs.front().index == e.index) {
                e.text += evs.front().text;
                evs.pop_front();
            }
            if (e.k == Ev::ERROR) {
                ended = true;
                n_err++;
                log(strf("%s %s error %d: %s", r.id.c_str(), job->peer.c_str(), e.status, e.text.c_str()));
                record(rid, "chat", "errors", ex.streaming() ? 200 : e.status, e.code, job.get(), &r);
                if (!r.stream || !ex.streaming()) { fail(e.status, e.text, "", e.code); return; }
                out += "data: " + err_body(e.text, err_type(e.status), "", e.code) + "\n\ndata: [DONE]\n\n";
                break;
            }
            if (r.stream && !ex.streaming()) {
                if (!begin()) {
                    client_left = true;
                    break;
                }
            }
            if (e.k == Ev::PROGRESS) { out += ": progress " + e.text + "\n\n"; continue; }      // A4: an SSE comment
            if (r.stream && !started) out += chunk("{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
            started = true;
            if (e.k == Ev::INTERNALS) {
                job->int_pending -= e.text.size();
                if (r.stream)
                    out += "data: {\"id\":\"" + r.id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job->created) +
                           ",\"model\":" + jq(info.model_id) + fp + ",\"choices\":[],\"internals\":" + e.text + "}\n\n";
                continue;
            }
            if (e.k == Ev::LOGPROB) {
                std::string& pend = lp_pend[e.index == 1 ? 1 : 0];
                if (!pend.empty()) pend += ',';
                pend += e.text;
                continue;
            }
            if (e.k == Ev::CONTENT || e.k == Ev::REASONING) {
                const bool c = e.k == Ev::CONTENT;
                if (r.stream)
                    out += chunk(std::string(c ? "{\"content\":" : "{\"reasoning_content\":") + jq(e.text) + "}", nullptr,
                                 r.logprobs ? lp_member(c, !c) : std::string());
                if (!r.stream || rec || (c && opt.log_content)) (c ? content : reasoning) += e.text;
                continue;
            }
            if (e.k == Ev::TOOL) {
                if (e.index != (int)calls.size()) continue;       // calls come in index order (generator contract)
                calls.push_back({"call_" + hex24(++id_counter), e.text, ""});
                if (r.stream)
                    out += chunk(strf("{\"tool_calls\":[{\"index\":%d,\"id\":", e.index) + jq(calls.back().id) +
                                 ",\"type\":\"function\",\"function\":{\"name\":" + jq(e.text) + ",\"arguments\":\"\"}}]}", nullptr);
                continue;
            }
            if (e.k == Ev::ARGS) {
                if (e.index < 0 || e.index >= (int)calls.size()) continue;
                if (r.stream)
                    out += chunk(strf("{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", e.index) + jq(e.text) + "}}]}", nullptr);
                if (!r.stream || rec) calls[(size_t)e.index].args += e.text;
                continue;
            }
            // FINISH
            ended = true;
            n_done++;
            double sec = std::chrono::duration<double>(Clock::now() - job->t_start).count();
            if (!r.incognito) log(strf("%s %s %s msgs=%zu -> %s, %d prompt (%d cached) + %d generated tokens, %.2f s%s", r.id.c_str(), job->peer.c_str(),
                     r.stream ? "stream" : "json", r.messages.size(), finish_str(e.why), e.usage.prompt_tokens, e.usage.cached_tokens,
                     e.usage.completion_tokens, sec, calls.empty() ? "" : strf(", %zu tool call(s)", calls.size()).c_str()));
            record(rid, "chat", "completed", 200, "", job.get(), &r, &e.usage, finish_str(e.why), &content);
            keep(&e.usage, finish_str(e.why), e.text);
            const std::string int_m = e.usage.internals_json.empty() ? std::string() : ",\"internals\":" + e.usage.internals_json;
            if (r.stream) {
                std::string ex_m = stop_member(e.text);
                if (e.usage.reasoning_truncated) ex_m += ",\"reasoning_truncated\":true";
                if (r.logprobs && (!lp_pend[0].empty() || !lp_pend[1].empty())) ex_m += lp_member(!lp_pend[0].empty(), !lp_pend[1].empty());
                out += chunk("{}", finish_str(e.why), ex_m, ",\"recipe\":" + recipe_json(r, e.usage, fingerprint()) + int_m);
                if (job->include_usage)
                    out += "data: {\"id\":\"" + r.id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(job->created) +
                           ",\"model\":" + jq(info.model_id) + fp + ",\"choices\":[],\"usage\":" + usage_json(e.usage) + "}\n\n";
                out += "data: [DONE]\n\n";
            } else {
                std::string b = "{\"id\":\"" + r.id + "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(job->created) +
                                ",\"model\":" + jq(info.model_id) + fp + ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" +
                                (!calls.empty() && all_space(content) ? std::string("null") : jq(content));
                if (!reasoning.empty()) b += ",\"reasoning_content\":" + jq(reasoning);
                if (!calls.empty()) {
                    b += ",\"tool_calls\":[";
                    for (size_t k = 0; k < calls.size(); k++) {
                        if (k) b += ',';
                        b += "{\"id\":" + jq(calls[k].id) + ",\"type\":\"function\",\"function\":{\"name\":" + jq(calls[k].name) +
                             ",\"arguments\":" + jq(calls[k].args) + "}}";
                    }
                    b += "]";
                }
                b += "},\"finish_reason\":\"" + std::string(finish_str(e.why)) + "\"" + stop_member(e.text) +
                     (e.usage.reasoning_truncated ? ",\"reasoning_truncated\":true" : "") +
                     (r.logprobs ? lp_member(true, r.include_reasoning) : std::string()) + "}],\"usage\":" + usage_json(e.usage) +
                     ",\"recipe\":" + recipe_json(r, e.usage, fingerprint()) + int_m + "}";
                ex.respond(200, "application/json", b, rid_h);
                return;
            }
            break;
        }
        if (client_left) break;
        if (r.stream && !out.empty()) {
            t_sent = Clock::now();
            if (!ex.send_chunk(out)) { client_left = true; break; }
        }
        if (ended && r.stream) ex.end_stream();
    }
    if (client_left) {
        abandon();
        if (!ended) {          // (ended: the generation was complete and already counted; only its last bytes were lost)
            n_cancel++;
            log(strf("%s %s client disconnected: generation cancelled", r.id.c_str(), job->peer.c_str()));
            record(rid, "chat", "cancelled", 499, "", job.get(), &r);
            keep(nullptr, nullptr, "");
        }
        ex.close_after();
        // the client is gone: whatever is attempted here fails silently; it only keeps the HTTP layer from adding a 500
        if (!ex.responded()) ex.respond(503, "application/json", err_body("client disconnected", "server_error"), rid_h);
    }
}

// ================================================================================================ requests of the server itself
LocalAnswer ApiServer::Impl::local_chat(const LocalChat& q) {
    LocalAnswer a;
    auto fail = [&](int status, const std::string& msg, const std::string& code) {
        a.outcome = "error";
        a.status = status;
        a.message = msg;
        a.code = code;
        return a;
    };
    if (!is_ready()) { a.outcome = "busy"; return a; }
    auto job = std::make_shared<Job>();
    {
        const std::string verr = json_validate(q.body, 64, (size_t)4 << 20);
        if (!verr.empty()) return fail(400, "malformed request: " + verr, "invalid_json");
        Json root = Json::parse(q.body.data(), q.body.size());
        BadParam bad;
        if (!parse_chat(root, job->req, job->include_usage, bad)) return fail(400, bad.msg, bad.code.empty() ? bad.param : bad.code);
    }
    if (!q.forced) {
        std::string why = gen.check(job->req);
        if (why.empty()) why = last_error(job->req);
        if (!why.empty()) return fail(400, why, "invalid_conversation");
    }
    job->req.id = a.id = new_id();
    job->req.want_trace = true;
    job->req.background = true;
    job->req.conversation = q.conversation;
    job->req.forced = q.forced;
    job->req.state_file = q.state_file;
    job->req.save_to = q.save_to;
    job->kind = q.kind;
    job->low = true;
    job->created = (long long)std::time(nullptr);
    job->peer = "engine";
    {
        std::lock_guard<std::mutex> g(qm);
        if (stopping) { a.outcome = "shutdown"; return a; }
        const long long t = t_client.load();
        if (current || !queue.empty() || (t && q.quiet_ms > 0 && steady_ms() - t < q.quiet_ms)) { a.outcome = "busy"; return a; }
        queue.push_back(job);
    }
    qcv.notify_all();
    const ChatRequest& r = job->req;
    bool ended = false;
    while (!ended) {
        std::deque<Ev> evs;
        {
            std::unique_lock<std::mutex> lk(job->m);
            job->cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return !job->evs.empty(); });
            evs.swap(job->evs);
        }
        for (Ev& e : evs) {
            if (e.k == Ev::CONTENT) a.content += e.text;
            else if (e.k == Ev::REASONING) a.reasoning += e.text;
            else if (e.k == Ev::TOOL) { if (e.index == (int)a.calls.size()) a.calls.push_back({"call_" + hex24(++id_counter), e.text, ""}); }
            else if (e.k == Ev::ARGS) { if (e.index >= 0 && e.index < (int)a.calls.size()) a.calls[(size_t)e.index].arguments += e.text; }
            else if (e.k == Ev::ERROR) {
                bool down = hooks::device_lost().load();
                { std::lock_guard<std::mutex> g(qm); down = down || stopping; }
                if (down) { a.outcome = "shutdown"; return a; }
                n_err++;
                record(a.id, q.kind.c_str(), "errors", e.status, e.code, job.get(), &r);
                return fail(e.status, e.text, e.code);
            } else if (e.k == Ev::FINISH) {
                ended = true;
                a.outcome = "completed";
                a.finish = finish_str(e.why);
                a.usage = e.usage;
                record(a.id, q.kind.c_str(), "completed", 200, "", job.get(), &r, &e.usage, a.finish.c_str(), &a.content);
                if (q.record && opt.on_step) {
                    StepRecord s{r, &a.usage, a.id, q.run, q.kind, "completed", a.content, a.reasoning, a.finish, e.text, a.calls, params_json(r, &a.usage), version_final};
                    opt.on_step(s);
                }
                break;
            }
        }
        if (ended) break;
        const char* why = nullptr;
        if (hooks::device_lost().load()) why = "shutdown";
        else if (job->yielded) why = "yielded";
        else if (job->api_cancel) why = "cancelled";
        else if (q.stop && q.stop()) why = "stopped";
        {
            std::lock_guard<std::mutex> g(qm);
            if (stopping) why = "shutdown";
            if (why) {
                job->cancel = true;
                if (auto it = std::find(queue.begin(), queue.end(), job); it != queue.end()) queue.erase(it);
            }
        }
        if (why) {
            a.outcome = why;
            record(a.id, q.kind.c_str(), "cancelled", 409, why, job.get(), &r);
            return a;
        }
        if (q.progress) q.progress(job->c_prompt, job->c_cached + job->c_ingested, job->c_generated);
    }
    return a;
}

// ================================================================================================ Workspace /api/*
static std::string query_param(std::string_view query, std::string_view key) {
    size_t p = 0;
    while (p < query.size()) {
        size_t amp = query.find('&', p);
        std::string_view part = query.substr(p, amp == std::string_view::npos ? std::string_view::npos : amp - p);
        size_t eq = part.find('=');
        if (eq != std::string_view::npos && part.substr(0, eq) == key)
            return std::string(part.substr(eq + 1));
        if (amp == std::string_view::npos) break;
        p = amp + 1;
    }
    return "";
}

// writes from another web site are refused: a browser sends Origin with every cross-site POST/PUT/DELETE, and a
// "simple" cross-site POST (text/plain, form) needs no preflight, so both the origin and the JSON type are checked
// ================================================================================================ snapshots, prompt cache
// A job on the engine thread that is not a chat (GET /v1/requests lists it, cancel works): fn fills the reply.
void ApiServer::Impl::run_job(http::Request& rq, http::Exchange& ex, const char* kind, std::function<void(TokenSink&, ApiReply&)> fn) {
    auto job = std::make_shared<Job>();
    job->req.id = "job-" + hex24(++id_counter);
    job->kind = kind;
    job->created = (long long)std::time(nullptr);
    job->peer = rq.peer;
    job->work = [fn = std::move(fn)](Job& j) { fn(j, j.reply); if (!j.cancel) j.finish(FinishReason::Stop, Usage()); };
    const std::vector<http::Header> id_h = {{"X-Request-Id", job->req.id}};
    bool full;
    {
        std::lock_guard<std::mutex> g(qm);
        full = queue_full();
        if (!full) { queue.push_back(job); yield_low(); }
    }
    const std::string& jid = job->req.id;
    if (full) {
        record(jid, kind, "rejected_busy", 503, "server_busy");
        return send_error(ex, 503, "the server is busy (generation queue full); retry later", "", "server_busy", {{"Retry-After", "1"}});
    }
    qcv.notify_all();
    for (;;) {
        std::deque<Ev> evs;
        {
            std::unique_lock<std::mutex> lk(job->m);
            job->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return !job->evs.empty(); });
            evs.swap(job->evs);
        }
        for (const Ev& e : evs) {
            if (e.k == Ev::ERROR) {
                record(jid, kind, "errors", e.status, e.code, job.get());
                return send_error(ex, e.status, e.text, "", e.code, id_h);
            }
            if (e.k != Ev::FINISH) continue;
            log(strf("%s %s %s -> %d%s%s", job->req.id.c_str(), job->peer.c_str(), kind, job->reply.status, job->reply.message.empty() ? "" : ": ",
                     job->reply.message.c_str()));
            record(jid, kind, job->reply.status < 400 ? "completed" : "errors", job->reply.status, job->reply.code, job.get());
            return send_reply(ex, job->reply, id_h);
        }
        if (job->api_cancel) {
            record(jid, kind, "cancelled", 409, "cancelled", job.get());
            return send_error(ex, 409, "the request was cancelled (POST /v1/requests/<id>/cancel)", "", "cancelled", id_h);
        }
        const bool gone = ex.client_gone(), lost = hooks::device_lost().load();
        if (!gone && !lost && !ex.stopping()) continue;
        job->cancel = true;
        {
            std::lock_guard<std::mutex> g(qm);
            if (auto it = std::find(queue.begin(), queue.end(), job); it != queue.end()) queue.erase(it);
        }
        if (gone) ex.close_after();
        record(jid, kind, lost ? "errors" : "cancelled", gone ? 499 : 503, lost ? "device_lost" : "", job.get());
        if (lost) return send_error(ex, 503, "the GPU is no longer available; the server is stopping", "", "device_lost", id_h);
        return send_error(ex, 503, gone ? "client disconnected" : "server shutting down", "", "", id_h);
    }
}

void ApiServer::Impl::handle_sessions(http::Request& rq, http::Exchange& ex) {
    const std::string& path = rq.path;
    const bool get = rq.method == "GET" || rq.method == "HEAD";
    ApiReply a;
    if (path == "/api/prompt-cache") { gen.prompt_cache(!get, a); return send_reply(ex, a); }
    if (path == "/api/sessions" && get) { gen.sessions_list(a); return send_reply(ex, a); }
    if (!gen.can_sessions()) return send_error(ex, 501, "snapshots are off on this server (--sessions-gb 0)", "", "not_implemented");
    if (path != "/api/sessions") {
        const size_t sl = path.find('/', 14);
        const std::string name = path.substr(14, sl == std::string::npos ? std::string::npos : sl - 14);
        if (!gen.session_name_ok(name)) return send_error(ex, 404, "no snapshot has this name", "name", "not_found");
        if (get) { gen.session_read(name, a); return send_reply(ex, a); }
        if (rq.method == "DELETE") { gen.session_delete(name, a); return send_reply(ex, a); }
        Json body;
        if (!read_json_body(rq, ex, body, true)) return;
        return run_job(rq, ex, "session_load", [this, name](TokenSink& s, ApiReply& r) { gen.session_load(name, s, r); });
    }
    Json root;
    if (!read_json_body(rq, ex, root, false)) return;
    if (!root.is_object()) return send_error(ex, 400, "the request body must be a JSON object");
    auto q = std::make_shared<SessionSave>();
    const Json* v = root.find("name");
    if (!v || !v->is_string() || !gen.session_name_ok(v->as_string()))
        return send_error(ex, 400, "'name' must be 1 to 64 characters of A-Z a-z 0-9 . _ - (and not a Windows device name)", "name");
    q->name = v->as_string();
    q->title = q->name;
    if (v = root.find("title"); v && !v->is_null()) {
        if (!v->is_string() || v->as_string().size() > 1024) return send_error(ex, 400, "'title' must be a string of at most 1024 bytes", "title");
        if (!v->as_string().empty()) q->title = v->as_string();
    }
    if (v = root.find("overwrite"); v && !v->is_null()) {
        if (!v->is_bool()) return send_error(ex, 400, "'overwrite' must be a boolean", "overwrite");
        q->overwrite = v->as_bool();
    }
    if (v = root.find("messages"); v && !v->is_null()) {
        BadParam bad;
        bool iu = false;
        if (!parse_chat(root, q->prompt, iu, bad)) return send_error(ex, 400, bad.msg, bad.param, bad.code);
        if (q->prompt.cont) return send_error(ex, 400, "'continue' is for a chat request: a snapshot ends with a complete message", "continue", "not_supported");
        const std::string why = gen.check(q->prompt);
        if (!why.empty()) return send_error(ex, 400, why, "messages", "invalid_conversation");
        const std::string& role = q->prompt.messages.back().role;
        if (role != "system" && role != "assistant")
            return send_error(ex, 400, "the messages of a snapshot must end with a system or an assistant message", "messages", "invalid_conversation");
        if (chat_has_images(q->prompt.messages)) return send_error(ex, 400, "images are not supported in the messages of a snapshot", "messages", "not_supported");
        q->from_messages = true;
        if (v = root.find("sources_json"); v && !v->is_null()) {
            if (!v->is_string() || v->as_string().size() > ((size_t)16 << 20)) return send_error(ex, 400, "'sources_json' must be a string of at most 16 MB", "sources_json");
            q->sources_json = v->as_string();
        }
    }
    root = Json();
    std::string().swap(rq.body);
    run_job(rq, ex, "session_save", [this, q](TokenSink& s, ApiReply& r) { gen.session_save(*q, s, r); });
}

// GET /api/backup: the file (backup.h). POST /api/backup/restore {"bytes":N} -> {"id","part_bytes"}, then
// PUT /api/backup/restore/<id>?offset=K with application/octet-stream, in order, then POST /api/backup/restore/<id>:
// everything is checked, then written. DELETE gives up.
void ApiServer::Impl::handle_backup(http::Request& rq, http::Exchange& ex) {
    static const std::string kBase = "/api/backup/restore";
    if (rq.path == "/api/backup") {
        const std::vector<http::Header> hd = {{"Cache-Control", "no-store"}, {"Content-Disposition", "attachment; filename=\"chonkstream-backup.jsonl\""}};
        if (ex.is_head()) { ex.respond(200, "application/x-ndjson", "", hd); return; }
        // a failure or a client that leaves ends the stream without the last line, and the file then counts as incomplete
        if (!ex.begin_stream(200, "application/x-ndjson", hd)) return;
        backup->write([&](std::string_view s) {
            for (; !s.empty(); s.remove_prefix(std::min(s.size(), (size_t)1 << 20)))
                if (ex.stopping() || !ex.send_chunk(s.substr(0, (size_t)1 << 20))) return false;
            return true;
        });
        ex.end_stream();
        return;
    }
    auto finish = [&](const StoreResult& r) { ex.respond(r.status, r.content_type, r.body, {{"Cache-Control", "no-store"}}); };
    const std::string id = rq.path.size() > kBase.size() ? rq.path.substr(kBase.size() + 1) : "";
    if (rq.method == "PUT") {
        const std::string* ct = rq.header("content-type");
        if (!ct || http::to_lower(ct->substr(0, ct->find(';'))) != "application/octet-stream") return send_error(ex, 415, "Content-Type must be application/octet-stream");
        const std::string o = query_param(rq.query, "offset");
        if (o.empty() || o.size() > 15 || o.find_first_not_of("0123456789") != std::string::npos) return send_error(ex, 400, "'offset' must be a whole number", "offset");
        return finish(backup->part(id, strtoull(o.c_str(), nullptr, 10), rq.body));
    }
    if (rq.method == "DELETE") return finish(backup->drop(id));
    Json body;
    if (!read_json_body(rq, ex, body, !id.empty())) return;
    finish(id.empty() ? backup->begin(body) : backup->finish(id));
}

void ApiServer::Impl::handle_workspace(http::Request& rq, http::Exchange& ex) {
    const std::string& path = rq.path;
    if (prefix_match(path, "/api/backup")) return handle_backup(rq, ex);
    const bool is_get = rq.method == "GET" || rq.method == "HEAD";
    if (!is_get) {
        if (rq.method != "DELETE") {
            const std::string* ct = rq.header("content-type");
            std::string mt = ct ? http::to_lower(ct->substr(0, ct->find(';'))) : std::string();
            while (!mt.empty() && (mt.back() == ' ' || mt.back() == '\t')) mt.pop_back();
            if (mt != "application/json") return send_error(ex, 415, "Content-Type must be application/json");
        }
    }
    auto parse_body = [&](Json& out) -> bool {
        // a chat with the Uncertainty view on holds about 50 values for each token of its answers
        const bool chat = prefix_match(path, "/api/conversations");
        std::string verr = chat ? json_validate(rq.body, 64, WorkspaceStore::kBodyValues) : json_validate(rq.body);
        if (chat && verr.compare(0, 20, "too many JSON values") == 0) {
            send_error(ex, 413, strf("this chat is too large to be saved: it holds more than %zu values. The details of the Uncertainty view take the most room", WorkspaceStore::kBodyValues), "", "too_large");
            return false;
        }
        if (!verr.empty()) { send_error(ex, 400, "malformed JSON body: " + verr, "", "invalid_json"); return false; }
        out = Json::parse(rq.body.data(), rq.body.size());
        if (const std::string e = workspace_body_error(path, out); !e.empty()) { send_error(ex, 400, e); return false; }
        return true;
    };
    auto finish = [&](const StoreResult& sr) {
        std::vector<http::Header> hdrs;
        if (sr.content_type == "application/json") hdrs.push_back({"Cache-Control", "no-store"});
        else hdrs.push_back({"Cache-Control", "private, max-age=3600"});
        if (!sr.content_disposition.empty()) hdrs.push_back({"Content-Disposition", sr.content_disposition});
        ex.respond(sr.status, sr.content_type, sr.body, hdrs);
    };

    if (path == "/api/projects") {
        if (is_get) return finish(store->list_projects());
        Json body;
        if (!parse_body(body)) return;
        return finish(store->create_project(body));
    }
    if (path.compare(0, 14, "/api/projects/") == 0) {
        std::string_view id(path.data() + 14, path.size() - 14);
        if (is_get) return finish(store->get_project(id));
        if (rq.method == "DELETE") return finish(store->delete_project(id));
        Json body;
        if (!parse_body(body)) return;
        return finish(store->update_project(id, body));
    }
    if (path == "/api/conversations") {
        if (is_get) return finish(store->list_conversations(query_param(rq.query, "project_id")));
        Json body;
        if (!parse_body(body)) return;
        return finish(store->create_conversation(body));
    }
    if (path.compare(0, 19, "/api/conversations/") == 0) {
        std::string_view id(path.data() + 19, path.size() - 19);
        if (is_get) return finish(store->get_conversation(id));
        if (rq.method == "DELETE") return finish(store->delete_conversation(id));
        Json body;
        if (!parse_body(body)) return;
        return finish(store->update_conversation(id, body));
    }
    if (path == "/api/files") {
        if (is_get) return finish(store->list_files());
        Json body;
        if (!parse_body(body)) return;
        return finish(store->upload_file(body));
    }
    if (path.compare(0, 11, "/api/files/") == 0) {
        std::string_view rest(path.data() + 11, path.size() - 11);
        if (rest.size() > 5 && rest.substr(rest.size() - 5) == "/meta") {
            return finish(store->get_file_meta(rest.substr(0, rest.size() - 5)));
        }
        if (is_get) return finish(store->get_file_data(rest));
        if (rq.method == "DELETE") return finish(store->delete_file(rest));
    }
    send_error(ex, 404, "unknown workspace route", "", "not_found");
}

// ================================================================================================ ApiServer
ApiServer::ApiServer(Generator& gen, const ApiOptions& opt) : m_(new Impl(gen, opt)) {
    m_->info = gen.info();
    m_->model_id = m_->info.model_id;
    m_->version_final = opt.version_json;
    m_->fp_final = opt.system_fingerprint;
    m_->ready_.store(!opt.start_loading, std::memory_order_release);
    if (!opt.workspace_dir.empty()) {
        m_->store.reset(new WorkspaceStore(opt.workspace_dir));
        m_->backup.reset(new WorkspaceBackup(*m_->store));
    }
    hooks::workspace() = m_->store.get();
    // first use of the hook containers here, on the constructing thread: a function-local static with a destructor
    // registers it with atexit, which blocks while exit() runs, and nc serve answers /health during a fatal load error
    // (main.cpp keeps the process up for 5 s inside an atexit handler)
    (void)hooks::routes(); (void)hooks::health(); (void)hooks::metrics(); (void)hooks::features(); (void)hooks::commands();
    (void)hooks::load_state(); (void)hooks::on_busy(); (void)hooks::tokenize(); (void)hooks::vram_ctl(); (void)hooks::request_vram();
    m_->self->p = m_.get();
    hooks::request_vram() = [w = m_->self](const std::string& mode, double gb) {
        std::lock_guard<std::mutex> g(w->mu);
        if (w->p) w->p->queue_vram(mode, gb);
    };
    privacy::engine().holds = [w = m_->self](const Generator::StateMatch& m) {
        std::lock_guard<std::mutex> g(w->mu);
        return w->p && w->p->is_ready() && w->p->gen.state_matches(m);
    };
    privacy::engine().drop = [w = m_->self](const Generator::StateMatch& m) {
        std::lock_guard<std::mutex> g(w->mu);
        return w->p ? w->p->drop_state(m) : std::string();
    };
    m_->token = opt.token.empty() ? guard::random_secret() : opt.token;
    m_->visitor_token = guard::random_secret();
    // every running or queued chat request holds an I/O thread while it waits: keep 3 more for /health, 503s, etc.
    http::Options ho = opt.http;
    // on every answer: no type guessing, no use by pages of another origin, nothing in it runs or is framed
    ho.headers = {{"X-Content-Type-Options", "nosniff"}, {"X-Frame-Options", "DENY"}, {"Referrer-Policy", "no-referrer"}, {"X-DNS-Prefetch-Control", "off"},
                  {"Cross-Origin-Resource-Policy", "same-origin"}, {"Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"}};
    ho.io_threads = std::max(ho.io_threads, std::max(opt.max_queue, 0) + 4);
    m_->http.reset(new http::Server(ho, [this](http::Request& rq, http::Exchange& ex) {
                                      SoftErrors soft;            // base.h: whatever a request holds, it ends with an answer, never with the process
                                      try {
                                          m_->handle(rq, ex);
                                      } catch (const FatalError& e) {
                                          m_->log(rq.peer + " " + rq.method + " " + rq.path + " failed: " + e.what());
                                          if (ex.responded() || ex.streaming()) throw;
                                          m_->send_error(ex, 500, "the request could not be handled (the reason is in the server log)");
                                      }
                                  },
                                  [this](const http::Request& rq, http::Exchange& ex) {
                                      const hooks::Route* hook = nullptr;
                                      Impl::Who who;
                                      return m_->admit(rq, ex, hook, who);
                                  }));
}

ApiServer::~ApiServer() {
    { std::lock_guard<std::mutex> g(m_->self->mu); m_->self->p = nullptr; }
    stop();
    if (hooks::workspace() == m_->store.get()) hooks::workspace() = nullptr;
}

std::string ApiServer::start() {
    {
        std::lock_guard<std::mutex> g(m_->qm);
        m_->stopping = false;
    }
    std::string e = m_->http->start();
    if (e.empty()) m_->log(strf("listening on http://%s:%d/", m_->opt.http.bind.find(':') != std::string::npos ? ("[" + m_->opt.http.bind + "]").c_str()
                                                                                                                  : m_->opt.http.bind.c_str(),
                                 m_->http->port()));
    return e;
}

int ApiServer::port() const { return m_->http->port(); }
const std::string& ApiServer::token() const { return m_->token; }
LocalAnswer ApiServer::local_chat(const LocalChat& q) { return m_->local_chat(q); }
std::string ApiServer::build_json() const { return m_->is_ready() ? m_->version_final : m_->opt.version_json; }

void ApiServer::set_ready(const std::string& version_json, const std::string& fingerprint) {
    if (m_->is_ready()) return;
    GeneratorInfo gi = m_->gen.info();
    gi.model_id = m_->model_id;              // read by /health at any time: never rewritten
    m_->info = gi;
    m_->version_final = version_json;
    m_->fp_final = fingerprint;
    m_->ready_.store(true, std::memory_order_release);
}
bool ApiServer::ready() const { return m_->is_ready(); }

void ApiServer::run() {
    for (;;) {
        std::shared_ptr<Job> j;
        {
            std::unique_lock<std::mutex> lk(m_->qm);
            m_->qcv.wait(lk, [&] { return m_->stopping || !m_->queue.empty(); });
            if (m_->stopping) {
                m_->current.reset();
                return;
            }
            auto it = std::find_if(m_->queue.begin(), m_->queue.end(), [](const std::shared_ptr<Job>& x) { return !x->low; });
            if (it == m_->queue.end()) it = m_->queue.begin();       // background work only when nobody else waits
            j = *it;
            m_->queue.erase(it);
            m_->current = j;
        }
        j->t_start = Clock::now();
        if (!j->cancel) {
            j->state.store(j->work ? 3 : 1, std::memory_order_relaxed);
            for (auto& f : hooks::on_busy()) if (f) f(true);
            try {
                if (hooks::device_lost().load()) j->error(503, "the GPU is no longer available; the server is stopping", "device_lost");
                else if (j->work) j->work(*j);
                else m_->gen.chat(j->req, *j);
            } catch (const std::exception& e) {
                if (hooks::device_lost().load()) j->error(503, "the GPU is no longer available; the server is stopping", "device_lost");
                else j->error(500, std::string("generator failure: ") + e.what(), "");
            } catch (...) {
                j->error(500, "generator failure", "");
            }
            if (!j->is_closed() && !j->cancel) j->error(500, "the generator returned without finishing", "");
            for (auto& f : hooks::on_busy()) if (f) f(false);
        }
        bool idle;
        {
            std::lock_guard<std::mutex> g(m_->qm);
            m_->current.reset();
            if (!j->low && !j->detached) m_->t_client = Impl::steady_ms();
            idle = m_->queue.empty() && !m_->stopping && !j->low;
        }
        if (idle && !hooks::device_lost().load()) {
            try { m_->gen.idle(); } catch (const std::exception& e) { m_->log(std::string("idle work failed: ") + e.what()); }
        }
    }
}

void ApiServer::stop() {
    std::lock_guard<std::mutex> sg(m_->stop_mu);
    {
        std::lock_guard<std::mutex> g(m_->qm);
        m_->stopping = true;
        for (auto& j : m_->queue) j->error(503, "server shutting down", "");
        m_->queue.clear();
        if (m_->current) m_->current->cancel = true;
    }
    m_->qcv.notify_all();
    m_->http->stop();
}

ApiStats ApiServer::stats() const {
    ApiStats s;
    s.chat_requests = m_->n_chat;
    s.completed = m_->n_done;
    s.cancelled = m_->n_cancel;
    s.rejected_busy = m_->n_busy;
    s.errors = m_->n_err;
    {
        std::lock_guard<std::mutex> g(m_->qm);
        s.queued = (int)m_->queue.size();
        s.busy = m_->current != nullptr;
    }
    s.http = m_->http->stats();
    return s;
}

} // namespace nc

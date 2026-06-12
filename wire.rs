//! Wire protocol for talking to foreign harnesses.
//!
//! JSON-lines over a byte stream (see the `harness` binary for the stdio
//! loop): one request object per line, one response object per line.
//!
//! Request:  {"id":1,"fno":101,"args":[ARG,...]}
//!           "id" is optional and echoed back; "args" is optional; a single
//!           non-array ARG means one argument; add "as":"text" to decode the
//!           result int array as a string.
//! Response: {"id":1,"ok":RESULT} or {"id":1,"err":"message"}
//!
//! K values on the wire: {"t":2,"n":3,"d":[1.0,2.0,3.0]} with nested "d"
//! entries for general lists (t 0). Accepted shorthands: a bare number
//! (atom), an array of numbers (int/float array), nested arrays (general
//! list), and {"s":"text"} (a string as an int array of Unicode code
//! points). Floats serialize NaN as null and +/-infinity as +/-1e999.

use crate::k::{K, KData};

/// Minimal JSON value. Integers and floats are kept distinct because K does.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    I(i64),
    F(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

// ===================================================================
// Parsing
// ===================================================================

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, self.i))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(format!("unexpected input at byte {}", self.i)),
        }
    }

    fn literal(&mut self, lit: &str, v: Json) -> Result<Json, String> {
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            Ok(v)
        } else {
            Err(format!("invalid literal at byte {}", self.i))
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.ws();
            self.expect(b':')?;
            let val = self.value()?;
            pairs.push((key, val));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(pairs));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
            }
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = self.peek().ok_or("unterminated string")?;
            self.i += 1;
            match c {
                b'"' => {
                    return String::from_utf8(out).map_err(|_| "invalid utf-8 in string".to_string());
                }
                b'\\' => {
                    let e = self.peek().ok_or("unterminated escape")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let cp = self.hex4()?;
                            let ch = if (0xD800..0xDC00).contains(&cp) {
                                // high surrogate: must be followed by \uXXXX low
                                if self.peek() == Some(b'\\') {
                                    self.i += 1;
                                    self.expect(b'u')?;
                                    let lo = self.hex4()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return Err("invalid low surrogate".to_string());
                                    }
                                    let c = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                    char::from_u32(c).ok_or("invalid code point")?
                                } else {
                                    return Err("lone surrogate".to_string());
                                }
                            } else {
                                char::from_u32(cp).ok_or("invalid code point")?
                            };
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(format!("bad escape at byte {}", self.i)),
                    }
                }
                _ => out.push(c),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".to_string());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4])
            .map_err(|_| "bad \\u escape".to_string())?;
        let v = u32::from_str_radix(s, 16).map_err(|_| "bad \\u escape".to_string())?;
        self.i += 4;
        Ok(v)
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        let mut is_int = true;
        while let Some(c) = self.peek() {
            match c {
                b'0'..=b'9' | b'-' | b'+' => self.i += 1,
                b'.' | b'e' | b'E' => {
                    is_int = false;
                    self.i += 1;
                }
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number".to_string())?;
        if is_int {
            if let Ok(v) = s.parse::<i64>() {
                return Ok(Json::I(v));
            }
        }
        s.parse::<f64>()
            .map(Json::F)
            .map_err(|e| format!("bad number '{}': {}", s, e))
    }
}

pub fn parse(s: &str) -> Result<Json, String> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing input at byte {}", p.i));
    }
    Ok(v)
}

// ===================================================================
// Serialization
// ===================================================================

pub fn to_string(j: &Json) -> String {
    let mut s = String::new();
    write_json(j, &mut s);
    s
}

fn write_json(j: &Json, out: &mut String) {
    match j {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::I(v) => out.push_str(&v.to_string()),
        Json::F(v) => {
            if v.is_nan() {
                out.push_str("null");
            } else if v.is_infinite() {
                out.push_str(if *v > 0.0 { "1e999" } else { "-1e999" });
            } else if *v == v.trunc() && v.abs() < 1e15 {
                // keep float-ness on the wire so round trips stay floats
                out.push_str(&format!("{:.1}", v));
            } else {
                out.push_str(&v.to_string());
            }
        }
        Json::Str(s) => write_str(s, out),
        Json::Arr(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(it, out);
            }
            out.push(']');
        }
        Json::Obj(pairs) => {
            out.push('{');
            for (i, (k, v)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                write_json(v, out);
            }
            out.push('}');
        }
    }
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

// ===================================================================
// K <-> Json
// ===================================================================

pub fn k_to_json(k: &K) -> Json {
    let d = match &k.data {
        KData::Ints(v) => Json::Arr(v.iter().map(|&x| Json::I(x)).collect()),
        KData::Floats(v) => Json::Arr(v.iter().map(|&x| Json::F(x)).collect()),
        KData::List(v) => Json::Arr(v.iter().map(k_to_json).collect()),
    };
    Json::Obj(vec![
        ("t".to_string(), Json::I(k.t)),
        ("n".to_string(), Json::I(k.n)),
        ("d".to_string(), d),
    ])
}

pub fn json_to_k(j: &Json) -> Result<K, String> {
    match j {
        Json::I(v) => Ok(K::ki(*v)),
        Json::F(v) => Ok(K::kf(*v)),
        Json::Str(s) => Ok(str_to_k(s)),
        Json::Arr(items) => arr_to_k(items),
        Json::Obj(_) => {
            if let Some(Json::Str(s)) = j.get("s") {
                return Ok(str_to_k(s));
            }
            let t = match j.get("t") {
                Some(Json::I(t)) => *t,
                _ => return Err("K object needs integer 't'".to_string()),
            };
            let d = j.get("d").ok_or("K object needs 'd'")?;
            let items = match d {
                Json::Arr(v) => v.as_slice(),
                single => std::slice::from_ref(single),
            };
            match t {
                -1 | 1 => {
                    let mut out = Vec::with_capacity(items.len());
                    for it in items {
                        match it {
                            Json::I(v) => out.push(*v),
                            _ => return Err("int K data must be integers".to_string()),
                        }
                    }
                    if t == -1 {
                        if out.len() != 1 {
                            return Err("int atom needs exactly one value".to_string());
                        }
                        Ok(K::ki(out[0]))
                    } else {
                        Ok(K::from_ints(out))
                    }
                }
                -2 | 2 => {
                    let mut out = Vec::with_capacity(items.len());
                    for it in items {
                        match it {
                            Json::F(v) => out.push(*v),
                            Json::I(v) => out.push(*v as f64),
                            Json::Null => out.push(f64::NAN),
                            _ => return Err("float K data must be numbers".to_string()),
                        }
                    }
                    if t == -2 {
                        if out.len() != 1 {
                            return Err("float atom needs exactly one value".to_string());
                        }
                        Ok(K::kf(out[0]))
                    } else {
                        Ok(K::from_floats(out))
                    }
                }
                0 => {
                    let mut out = Vec::with_capacity(items.len());
                    for it in items {
                        out.push(json_to_k(it)?);
                    }
                    Ok(K::from_list(out))
                }
                _ => Err(format!("unsupported K type tag {}", t)),
            }
        }
        _ => Err("cannot convert null/bool to K".to_string()),
    }
}

fn arr_to_k(items: &[Json]) -> Result<K, String> {
    if items.iter().all(|i| matches!(i, Json::I(_))) {
        let v = items
            .iter()
            .map(|i| match i {
                Json::I(v) => *v,
                _ => unreachable!(),
            })
            .collect();
        return Ok(K::from_ints(v));
    }
    if items
        .iter()
        .all(|i| matches!(i, Json::I(_) | Json::F(_) | Json::Null))
    {
        let v = items
            .iter()
            .map(|i| match i {
                Json::F(v) => *v,
                Json::I(v) => *v as f64,
                _ => f64::NAN,
            })
            .collect();
        return Ok(K::from_floats(v));
    }
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        out.push(json_to_k(it)?);
    }
    Ok(K::from_list(out))
}

/// Encode text as K: an int array of Unicode code points.
pub fn str_to_k(s: &str) -> K {
    K::from_ints(s.chars().map(|c| c as i64).collect())
}

/// Decode an int-array K back to text.
pub fn k_to_string(k: &K) -> Result<String, String> {
    match &k.data {
        KData::Ints(v) => {
            let mut s = String::with_capacity(v.len());
            for &cp in v {
                let c = u32::try_from(cp)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| format!("value error: {} is not a valid code point", cp))?;
                s.push(c);
            }
            Ok(s)
        }
        _ => Err("type error: expected an int array encoding text".to_string()),
    }
}

// ===================================================================
// Request dispatch
// ===================================================================

/// Process one request line, returning one response line (no trailing \n).
pub fn handle_line(line: &str) -> String {
    let req = match parse(line) {
        Ok(j) => j,
        Err(e) => return respond_err(&Json::Null, &format!("parse error: {}", e)),
    };
    let id = req.get("id").cloned().unwrap_or(Json::Null);
    let fno = match req.get("fno") {
        Some(Json::I(v)) => *v,
        _ => return respond_err(&id, "request needs an integer 'fno'"),
    };
    let mut args = Vec::new();
    match req.get("args") {
        None => {}
        Some(Json::Arr(items)) => {
            for it in items {
                match json_to_k(it) {
                    Ok(k) => args.push(k),
                    Err(e) => return respond_err(&id, &e),
                }
            }
        }
        Some(single) => match json_to_k(single) {
            Ok(k) => args.push(k),
            Err(e) => return respond_err(&id, &e),
        },
    }

    // A panic inside a handler (or a va primitive) must become an error
    // reply, not kill the server other harnesses are attached to.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi::registry()
            .read()
            .map_err(|_| "registry lock poisoned".to_string())
            .and_then(|reg| reg.call(fno, &args))
    }));
    let result = match outcome {
        Ok(r) => r,
        Err(p) => Err(panic_message(p)),
    };

    match result {
        Ok(k) => {
            if matches!(req.get("as"), Some(Json::Str(s)) if s == "text") {
                match k_to_string(&k) {
                    Ok(s) => respond_ok(&id, Json::Str(s)),
                    Err(e) => respond_err(&id, &e),
                }
            } else {
                respond_ok(&id, k_to_json(&k))
            }
        }
        Err(e) => respond_err(&id, &e),
    }
}

fn respond_ok(id: &Json, ok: Json) -> String {
    to_string(&Json::Obj(vec![
        ("id".to_string(), id.clone()),
        ("ok".to_string(), ok),
    ]))
}

fn respond_err(id: &Json, msg: &str) -> String {
    to_string(&Json::Obj(vec![
        ("id".to_string(), id.clone()),
        ("err".to_string(), Json::Str(msg.to_string())),
    ]))
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        format!("panic: {}", s)
    } else if let Some(s) = p.downcast_ref::<String>() {
        format!("panic: {}", s)
    } else {
        "panic in foreign function".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_round_trip() {
        let src = r#"{"id":7,"fno":101,"args":[[0.5,1],{"s":"hi \"there\"\n"}],"flag":true,"x":null}"#;
        let v = parse(src).unwrap();
        let re = parse(&to_string(&v)).unwrap();
        assert_eq!(v, re);
    }

    #[test]
    fn test_k_round_trip() {
        let k = K::from_list(vec![
            K::from_ints(vec![1, 2]),
            K::from_floats(vec![0.5, f64::NAN]),
            K::ki(-7),
        ]);
        let back = json_to_k(&parse(&to_string(&k_to_json(&k))).unwrap()).unwrap();
        assert_eq!(back.t, 0);
        let items = back.kk_data();
        assert_eq!(items[0].ki_data(), &[1, 2]);
        assert!((items[1].kf_data()[0] - 0.5).abs() < 1e-15);
        assert!(items[1].kf_data()[1].is_nan());
        assert_eq!(items[2].t, -1);
        assert_eq!(items[2].ki_data(), &[-7]);
    }

    #[test]
    fn test_string_round_trip() {
        let k = str_to_k("hello, world");
        assert_eq!(k_to_string(&k).unwrap(), "hello, world");
    }

    #[test]
    fn test_handle_line_sin() {
        let resp = handle_line(r#"{"id":1,"fno":101,"args":[[0.0,0.0]]}"#);
        let j = parse(&resp).unwrap();
        assert_eq!(j.get("id"), Some(&Json::I(1)));
        let ok = j.get("ok").unwrap();
        assert_eq!(ok.get("t"), Some(&Json::I(2)));
    }

    #[test]
    fn test_handle_line_errors() {
        assert!(handle_line(r#"{"fno":999,"args":[1]}"#).contains("unknown"));
        assert!(handle_line(r#"{"fno":104,"args":[1]}"#).contains("arity"));
        assert!(handle_line("not json").contains("parse error"));
        // shape mismatch is caught and reported, not panicked
        let resp = handle_line(r#"{"fno":104,"args":[[1,2,3],[1,2]]}"#);
        assert!(resp.contains("err"));
    }

    #[test]
    fn test_panic_becomes_error() {
        crate::ffi::registry()
            .write()
            .unwrap()
            .register(9002, 1, |_| panic!("boom"));
        let resp = handle_line(r#"{"fno":9002,"args":[1]}"#);
        assert!(resp.contains("panic: boom"));
    }
}

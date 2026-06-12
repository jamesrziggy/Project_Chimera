//! Safe BCPL-style FFI registry and dispatcher.
//!
//! BCPL links separately compiled segments through its global vector: a
//! writable table of numbered slots, with library routines at agreed fixed
//! numbers and every value a single machine word. This module applies that
//! idea to K: integer function numbers (`fno`) map to handlers that take and
//! return K objects, so foreign harnesses call by number with no shared
//! symbols or type signatures (see `wire` for the stdio transport).
//!
//! Dispatch is valence-driven: the registered argument count decides how a
//! K argument object is unpacked, never the argument's runtime type.

use crate::k::{K, KData};
use crate::va;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// A registered foreign function taking exactly `valence` K arguments.
pub type Handler = Box<dyn Fn(&[K]) -> Result<K, String> + Send + Sync>;

struct Entry {
    valence: usize,
    handler: Handler,
}

/// Writable global-vector-style table: function number -> handler.
pub struct Registry {
    table: HashMap<i64, Entry>,
}

#[allow(dead_code)]
impl Registry {
    pub fn new() -> Registry {
        Registry {
            table: HashMap::new(),
        }
    }

    /// Registry pre-loaded with the built-in library slots (101..=105).
    pub fn with_builtins() -> Registry {
        let mut r = Registry::new();
        r.register(101, 1, |args| apply_monadic_f64(&args[0], f64::sin));
        r.register(102, 1, |args| apply_monadic_f64(&args[0], f64::cos));
        r.register(103, 1, |args| apply_monadic_f64(&args[0], f64::ln));
        r.register(104, 2, |args| {
            can_add(&args[0], &args[1])?;
            Ok(va::plus(&args[0], &args[1]))
        });
        r.register(105, 1, |args| sum_all(&args[0]));
        r
    }

    /// Install (or replace) a function at slot `fno`.
    pub fn register<F>(&mut self, fno: i64, valence: usize, handler: F)
    where
        F: Fn(&[K]) -> Result<K, String> + Send + Sync + 'static,
    {
        self.table.insert(
            fno,
            Entry {
                valence,
                handler: Box::new(handler),
            },
        );
    }

    /// Declared argument count of `fno`, if registered.
    pub fn valence(&self, fno: i64) -> Option<usize> {
        self.table.get(&fno).map(|e| e.valence)
    }

    /// Call `fno` with already-unpacked arguments.
    pub fn call(&self, fno: i64, args: &[K]) -> Result<K, String> {
        let entry = self
            .table
            .get(&fno)
            .ok_or_else(|| format!("value error: unknown foreign function ID {}", fno))?;
        if args.len() != entry.valence {
            return Err(format!(
                "arity error: fno {} expects {} argument(s), got {}",
                fno,
                entry.valence,
                args.len()
            ));
        }
        (entry.handler)(args)
    }

    /// Call `fno`, unpacking the K argument object by the declared valence:
    /// valence 1 takes `args` whole (a general list is ONE argument);
    /// valence n>1 requires a general list of exactly n elements.
    pub fn call_k(&self, fno: i64, args: &K) -> Result<K, String> {
        let valence = self
            .valence(fno)
            .ok_or_else(|| format!("value error: unknown foreign function ID {}", fno))?;
        if valence == 1 {
            self.call(fno, std::slice::from_ref(args))
        } else {
            if args.t != 0 {
                return Err(format!(
                    "arity error: fno {} expects {} arguments passed as a general list",
                    fno, valence
                ));
            }
            self.call(fno, args.kk_data())
        }
    }
}

/// Shared process-wide registry (BCPL: the global vector). Do not call
/// `registry().write()` from inside a handler — that deadlocks.
pub fn registry() -> &'static RwLock<Registry> {
    static REG: OnceLock<RwLock<Registry>> = OnceLock::new();
    REG.get_or_init(|| RwLock::new(Registry::with_builtins()))
}

/// BCPL-style dispatcher over the shared registry (K-facing entry point).
pub fn cfuncs(fno: i64, args: &K) -> Result<K, String> {
    registry()
        .read()
        .map_err(|_| "registry lock poisoned".to_string())?
        .call_k(fno, args)
}

/// Helper to apply a monadic f64 function element-wise on K.
/// Supports atoms, arrays of ints/floats, and lists recursively.
fn apply_monadic_f64<F>(x: &K, op: F) -> Result<K, String>
where
    F: Fn(f64) -> f64 + Copy,
{
    match x.t {
        -1 => {
            // Int atom -> Float atom
            let val = x.ki_data()[0];
            Ok(K::kf(op(val as f64)))
        }
        -2 => {
            // Float atom
            let val = x.kf_data()[0];
            Ok(K::kf(op(val)))
        }
        1 => {
            // Int array -> Float array
            let res: Vec<f64> = x.ki_data().iter().map(|&val| op(val as f64)).collect();
            Ok(K::from_floats(res))
        }
        2 => {
            // Float array
            let res: Vec<f64> = x.kf_data().iter().map(|&val| op(val)).collect();
            Ok(K::from_floats(res))
        }
        0 => {
            // General list -> recurse element-wise
            let mut res = Vec::new();
            for item in x.kk_data() {
                res.push(apply_monadic_f64(item, op)?);
            }
            Ok(K::from_list(res))
        }
        _ => Err(format!("type error: expected numeric data, got tag {}", x.t)),
    }
}

/// Pre-validation helper to verify that two K objects are compatible for addition
/// without triggering internal panics in va::plus.
fn can_add(a: &K, b: &K) -> Result<(), String> {
    let at = a.t;
    let bt = b.t;
    let an = a.n;
    let bn = b.n;

    // Supported tags are int, float, list (1, 2, -1, -2, 0)
    if !matches!(at, -2 | -1 | 0 | 1 | 2) || !matches!(bt, -2 | -1 | 0 | 1 | 2) {
        return Err(format!(
            "type error: unsupported type for FFI addition: at={}, bt={}",
            at, bt
        ));
    }

    // Check list dimensions if both are lists/arrays
    if an != bn && an != 1 && bn != 1 {
        return Err(format!(
            "length error: incompatible shapes for FFI addition: {} vs {}",
            an, bn
        ));
    }

    if at == 0 || bt == 0 {
        match (&a.data, &b.data) {
            (KData::List(la), _) if at == 0 && bt != 0 => {
                for item in la {
                    can_add(item, b)?;
                }
            }
            (_, KData::List(lb)) if at != 0 && bt == 0 => {
                for item in lb {
                    can_add(a, item)?;
                }
            }
            (KData::List(la), KData::List(lb)) => {
                if la.len() != lb.len() {
                    return Err(format!(
                        "length error: list elements mismatch {} vs {}",
                        la.len(),
                        lb.len()
                    ));
                }
                for (item_a, item_b) in la.iter().zip(lb.iter()) {
                    can_add(item_a, item_b)?;
                }
            }
            _ => return Err("corrupt K object: tag is list but data variant mismatch".to_string()),
        }
    }
    Ok(())
}

/// Sum reduction over a K value; general lists reduce with va::plus.
fn sum_all(x: &K) -> Result<K, String> {
    match x.t {
        -1 | -2 => Ok(x.clone()), // Atom sum is the atom itself
        1 => {
            let sum: i64 = x.ki_data().iter().sum();
            Ok(K::ki(sum))
        }
        2 => {
            let sum: f64 = x.kf_data().iter().sum();
            Ok(K::kf(sum))
        }
        0 => {
            let items = x.kk_data();
            if items.is_empty() {
                return Ok(K::ki(0));
            }
            let mut acc = items[0].clone();
            for item in &items[1..] {
                can_add(&acc, item)?;
                acc = va::plus(&acc, item);
            }
            Ok(acc)
        }
        _ => Err(format!(
            "type error: sum_all expects numeric list/atom, got tag {}",
            x.t
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valence_driven_monadic_list() {
        // A general list is ONE argument to a valence-1 function
        let matrix = K::from_list(vec![
            K::from_floats(vec![0.0, 1.0]),
            K::from_floats(vec![2.0, 3.0]),
        ]);
        let res = cfuncs(101, &matrix).unwrap();
        assert_eq!(res.t, 0);
        assert_eq!(res.kk_data().len(), 2);

        // sum_all over a list of vectors reduces with plus
        let lov = K::from_list(vec![K::from_ints(vec![1, 2]), K::from_ints(vec![3, 4])]);
        let sum = cfuncs(105, &lov).unwrap();
        assert_eq!(sum.ki_data(), &[4, 6]);
    }

    #[test]
    fn test_arity_and_unknown_errors() {
        let three = K::from_list(vec![K::ki(1), K::ki(2), K::ki(3)]);
        assert!(cfuncs(104, &three).unwrap_err().contains("arity"));
        assert!(cfuncs(104, &K::ki(1)).unwrap_err().contains("arity"));
        assert!(cfuncs(999, &K::ki(1)).unwrap_err().contains("unknown"));
    }

    #[test]
    fn test_runtime_registration() {
        registry()
            .write()
            .unwrap()
            .register(9001, 1, |args| Ok(va::negate(&args[0])));
        let res = cfuncs(9001, &K::from_ints(vec![1, 2])).unwrap();
        assert_eq!(res.ki_data(), &[-1, -2]);
    }
}

use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

thread_local! {
    static ENCODER: RefCell<Option<slpz::Compressor>> =
        RefCell::new(slpz::Compressor::new(3));
    static DECODER: RefCell<Option<slpz::Decompressor>> =
        RefCell::new(slpz::Decompressor::new());
}

#[pyfunction]
fn encode<'py>(py: Python<'py>, data: &Bound<'py, PyBytes>) -> PyResult<Bound<'py, PyBytes>> {
    let input = data.as_bytes();
    let output = py
        .allow_threads(|| {
            ENCODER.with(|context| {
                let mut context = context.borrow_mut();
                let encoder = context
                    .as_mut()
                    .ok_or("could not initialize SLPZ compressor")?;
                slpz::compress(encoder, input).map_err(|_| "could not compress Slippi replay")
            })
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &output))
}

#[pyfunction]
fn decode<'py>(py: Python<'py>, data: &Bound<'py, PyBytes>) -> PyResult<Bound<'py, PyBytes>> {
    let input = data.as_bytes();
    let header = input
        .get(..24)
        .ok_or_else(|| PyValueError::new_err("truncated SLPZ header"))?;
    let mut previous = header.len();
    for offset in header[4..20].chunks_exact(4) {
        let offset = u32::from_be_bytes(offset.try_into().unwrap()) as usize;
        if offset < previous || offset > input.len() {
            return Err(PyValueError::new_err("invalid SLPZ section offsets"));
        }
        previous = offset;
    }
    let output = py
        .allow_threads(|| {
            DECODER.with(|context| {
                let mut context = context.borrow_mut();
                let decoder = context
                    .as_mut()
                    .ok_or("could not initialize SLPZ decompressor")?;
                // Upstream can panic while unpacking malformed event data.
                match catch_unwind(AssertUnwindSafe(|| slpz::decompress(decoder, input))) {
                    Ok(result) => result.map_err(|_| "could not decompress SLPZ replay"),
                    Err(_) => {
                        *context = slpz::Decompressor::new();
                        Err("invalid SLPZ event data")
                    }
                }
            })
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &output))
}

#[pymodule]
fn slippi_slpz_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(encode, module)?)?;
    module.add_function(wrap_pyfunction!(decode, module)?)?;
    Ok(())
}

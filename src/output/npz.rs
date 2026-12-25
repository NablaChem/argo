//! NumPy archives: an uncompressed zip of `.npy` files (and others), as `numpy.savez` writes them.
//! Formats: PKWARE APPNOTE 6.3; numpy.lib.format, version 1.0.

use std::path::Path;

/// Numbers or strings of an array, the last index running fastest.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Text(Vec<String>),
}

/// The length NumPy gives every string of an array: that of the longest, at least 1.
fn width(v: &[String]) -> usize {
    v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1)
}

/// A `.npy` file.
pub fn npy(shape: &[usize], data: &Data) -> Vec<u8> {
    let (kind, length) = match data {
        Data::F64(v) => ("<f8".to_string(), v.len()),
        Data::I64(v) => ("<i8".to_string(), v.len()),
        Data::Text(v) => (format!("<U{}", width(v)), v.len()),
    };
    assert_eq!(shape.iter().product::<usize>(), length, "shape {shape:?}");
    let sizes: Vec<String> = shape.iter().map(usize::to_string).collect();
    // One dimension keeps its comma: (3,) is a tuple.
    let sizes = sizes.join(", ") + if shape.len() == 1 { "," } else { "" };
    let mut header = format!("{{'descr': '{kind}', 'fortran_order': False, 'shape': ({sizes}), }}");
    // The numbers start at a multiple of 64 bytes.
    let start = (10 + header.len() + 1).next_multiple_of(64);
    header += &" ".repeat(start - 11 - header.len());
    header.push('\n');
    let mut out = Vec::with_capacity(start + 8 * length);
    out.extend(b"\x93NUMPY\x01\x00");
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    match data {
        Data::F64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        Data::I64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        // Four bytes per character, filled up with zeros.
        Data::Text(v) => {
            let n = width(v);
            for s in v {
                let filled = s.chars().map(u32::from).chain(std::iter::repeat(0)).take(n);
                filled.for_each(|c| out.extend(c.to_le_bytes()));
            }
        }
    }
    out
}

const CRC: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0, |c, b| CRC[((c ^ u32::from(*b)) & 0xFF) as usize] ^ (c >> 8))
}

/// An uncompressed zip archive of the files (name, content).
pub fn zip(files: &[(String, Vec<u8>)]) -> Result<Vec<u8>, String> {
    let (mut out, mut index) = (Vec::new(), Vec::new());
    let u16s = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let small = |n: usize| u32::try_from(n).map_err(|_| "the arrays take more than 4 GB".to_string());
    for (name, content) in files {
        let offset = small(out.len())?;
        // Version 2.0, UTF-8 names, stored; 1 January 1980, the earliest time there is.
        let mut common = u16s(&[20, 1 << 11, 0, 0, 0x21]);
        common.extend(crc32(content).to_le_bytes());
        common.extend(small(content.len())?.to_le_bytes().repeat(2));
        common.extend(u16s(&[name.len() as u16, 0]));
        out.extend(b"PK\x03\x04");
        out.extend(&common);
        out.extend(name.as_bytes());
        out.extend(content);
        index.extend(b"PK\x01\x02");
        index.extend(u16s(&[20]));
        index.extend(&common);
        index.extend(u16s(&[0, 0, 0, 0, 0]));
        index.extend(offset.to_le_bytes());
        index.extend(name.as_bytes());
    }
    let start = small(out.len())?;
    let count = files.len() as u16;
    out.extend(&index);
    out.extend(b"PK\x05\x06");
    out.extend(u16s(&[0, 0, count, count]));
    out.extend((index.len() as u32).to_le_bytes());
    out.extend(start.to_le_bytes());
    out.extend(u16s(&[0]));
    Ok(out)
}

/// The files in an archive made by [`zip`].
pub fn read(path: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let number = |at: usize, n: usize| (0..n).rev().fold(0, |v, k| v << 8 | bytes[at + k] as usize);
    let (mut files, mut at) = (Vec::new(), 0);
    while bytes[at..].starts_with(b"PK\x03\x04") {
        let (size, name) = (number(at + 18, 4), number(at + 26, 2));
        let start = at + 30 + name + number(at + 28, 2);
        let content = bytes[start..start + size].to_vec();
        if crc32(&content) != number(at + 14, 4) as u32 {
            return Err(format!("{}: damaged", path.display()));
        }
        files.push((String::from_utf8_lossy(&bytes[at + 30..at + 30 + name]).into_owned(), content));
        at = start + size;
    }
    Ok(files)
}

/// Shape and content of the array `name` of an archive.
pub fn array(path: &Path, name: &str) -> Result<(Vec<usize>, Data), String> {
    let files = read(path)?;
    let file = files.iter().find(|f| f.0 == format!("{name}.npy"));
    let (_, bytes) = file.ok_or_else(|| format!("{}: no array {name}", path.display()))?;
    let start = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = String::from_utf8_lossy(&bytes[10..start]);
    let inside = |from: &str| header.split(from).nth(1).and_then(|h| h.split(')').next()).expect("a header");
    let shape = inside("'shape': (").split(',').filter_map(|n| n.trim().parse().ok()).collect();
    if let Some(n) = header.split("'<U").nth(1).and_then(|h| h.split('\'').next()).and_then(|n| n.parse::<usize>().ok())
    {
        let character = |b: &[u8]| char::from_u32(u32::from_le_bytes(b.try_into().expect("4 bytes")));
        let text = |b: &[u8]| b.chunks_exact(4).filter_map(character).take_while(|&c| c != '\0').collect();
        return Ok((shape, Data::Text(bytes[start..].chunks_exact(4 * n).map(text).collect())));
    }
    let numbers = bytes[start..].chunks_exact(8).map(|b| b.try_into().expect("8 bytes"));
    let data = match header.contains("<f8") {
        true => Data::F64(numbers.map(f64::from_le_bytes).collect()),
        false => Data::I64(numbers.map(i64::from_le_bytes).collect()),
    };
    Ok((shape, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_of_the_standard_example() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    /// Byte by byte what NumPy 2 writes with `numpy.save`.
    #[test]
    fn an_array_as_numpy_saves_it() {
        let bytes = npy(&[2, 1], &Data::F64(vec![1.0, -2.0]));
        assert_eq!(bytes.len(), 128 + 16);
        assert_eq!(&bytes[..10], b"\x93NUMPY\x01\x00\x76\x00");
        assert!(bytes[10..].starts_with(b"{'descr': '<f8', 'fortran_order': False, 'shape': (2, 1), }  "));
        assert_eq!(bytes[127], b'\n');
        assert_eq!(&bytes[128..136], &1f64.to_le_bytes());
        assert!(String::from_utf8_lossy(&npy(&[3], &Data::I64(vec![1, 2, 3]))).contains("'<i8'"));
        assert!(String::from_utf8_lossy(&npy(&[3], &Data::I64(vec![1, 2, 3]))).contains("'shape': (3,), }"));
    }

    /// Byte by byte what NumPy 2 writes for `numpy.array(["ab", "ö"])`.
    #[test]
    fn strings_as_numpy_saves_them() {
        let bytes = npy(&[2], &Data::Text(vec!["ab".into(), "ö".into()]));
        assert!(bytes[10..].starts_with(b"{'descr': '<U2', 'fortran_order': False, 'shape': (2,), }  "));
        assert_eq!(&bytes[128..], b"a\0\0\0b\0\0\0\xf6\0\0\0\0\0\0\0");
        assert!(String::from_utf8_lossy(&npy(&[0], &Data::Text(vec![]))).contains("'<U1'"));
    }

    #[test]
    fn archives_can_be_read_again() {
        let path = std::env::temp_dir().join(format!("argo-npz-{}.npz", std::process::id()));
        let (a, b) = (Data::F64((0..6).map(f64::from).collect()), Data::I64(vec![]));
        let files = [
            ("a.npy".to_string(), npy(&[2, 3], &a)),
            ("b.npy".to_string(), npy(&[0, 3], &b)),
            ("events.jsonl".to_string(), b"{}\n".to_vec()),
        ];
        std::fs::write(&path, zip(&files).unwrap()).unwrap();
        assert_eq!(read(&path).unwrap(), files);
        assert_eq!(array(&path, "a").unwrap(), (vec![2, 3], a));
        assert_eq!(array(&path, "b").unwrap(), (vec![0, 3], b));
        assert!(array(&path, "c").is_err());
        std::fs::remove_file(&path).unwrap();
    }
}

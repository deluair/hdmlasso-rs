//! Complete-case numeric projection. Only requested fields participate in filtering.
use super::*;
use serde_json::Value;
use std::{collections::HashSet, io::Read};

#[derive(Debug)]
pub struct Table {
    pub columns: Vec<Vec<f64>>,
    pub dropped: usize,
}
fn number(field: &str) -> Result<Option<f64>> {
    let s = field.trim();
    if ["", ".", "null", "na", "n/a", "nan"]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    let v: f64 = s.parse().map_err(|_| "non-numeric field")?;
    if !v.is_finite() {
        return Err("nonfinite field");
    }
    Ok(Some(v))
}

impl Table {
    fn empty(names: &[&str]) -> Result<Self> {
        if names.is_empty()
            || names.contains(&"")
            || names.iter().collect::<HashSet<_>>().len() != names.len()
        {
            return Err("expected distinct field names");
        }
        Ok(Self {
            columns: vec![vec![]; names.len()],
            dropped: 0,
        })
    }
    fn push(&mut self, row: &[Option<f64>]) {
        if row.contains(&None) {
            self.dropped += 1;
        } else {
            for (c, v) in self.columns.iter_mut().zip(row) {
                c.push(v.unwrap());
            }
        }
    }
    fn finish(self) -> Result<Self> {
        if self.columns[0].is_empty() {
            Err("no complete rows")
        } else {
            Ok(self)
        }
    }
    pub fn csv(reader: impl Read, names: &[&str]) -> Result<Self> {
        let mut table = Self::empty(names)?;
        let mut input = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(reader);
        let header = input.headers().map_err(|_| "invalid CSV header")?;
        let mut ids = vec![];
        for name in names {
            let mut matches = header.iter().enumerate().filter(|(_, s)| s == name);
            ids.push(matches.next().ok_or("missing CSV field")?.0);
            if matches.next().is_some() {
                return Err("ambiguous CSV field");
            }
        }
        let mut row = vec![None; names.len()];
        let mut record = csv::StringRecord::new();
        while input
            .read_record(&mut record)
            .map_err(|_| "invalid CSV record")?
        {
            for (a, &i) in row.iter_mut().zip(&ids) {
                *a = number(&record[i])?;
            }
            table.push(&row);
        }
        table.finish()
    }
    /// JSON array of records. Null or absent fields mark incomplete observations.
    pub fn json(reader: impl Read, names: &[&str]) -> Result<Self> {
        let mut table = Self::empty(names)?;
        let data: Vec<Value> = serde_json::from_reader(reader).map_err(|_| "invalid JSON array")?;
        let mut row = vec![None; names.len()];
        let mut found = vec![false; names.len()];
        for item in data {
            let obj = item.as_object().ok_or("expected JSON objects")?;
            for ((a, name), seen) in row.iter_mut().zip(names).zip(&mut found) {
                *seen |= obj.contains_key(*name);
                *a = match obj.get(*name) {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => number(s)?,
                    Some(v) => Some(v.as_f64().ok_or("expected numeric JSON field")?),
                };
            }
            table.push(&row);
        }
        if found.contains(&false) {
            return Err("missing JSON field");
        }
        table.finish()
    }
}

use std::collections::HashMap;

use kiddo::{ImmutableKdTree, SquaredEuclidean};

use hdf5_metno as hdf5;
use nalgebra::{Point2, Rotation2, point};

use crate::io::hdf5_types::DriftMapPoint;
use crate::io::read_hdf5;
use crate::random::{choice_nonexhaustive, exp_survival_n};

#[derive(Debug, Clone)]
pub struct LTprob {
    pub sensor_id: u16,
    pub prob: f64,
}

pub struct S1LightTable {
    probs: Vec<f32>,
    sensor_id: Vec<u16>,
    z: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}

pub struct S2LightTable {
    probs: Vec<f32>,
    sensor_id: Vec<u16>,
    x: Vec<f32>,
    y: Vec<f32>,
}

pub struct DriftTable {
    points: Vec<Vec<Point2<f32>>>,
    t_aves: Vec<f64>,
    probs: Vec<Vec<f64>>,
    tree: ImmutableKdTree<f32, 2>,
}

impl S1LightTable {
    pub fn from_file(filename: &str) -> hdf5::Result<Self> {
        let file = hdf5::File::open(filename)?;
        let dataset = file.dataset("/S1/LT")?;
        let sensor_id = file.dataset("/S1/sensor_id")?.read_1d::<u16>()?.to_vec();
        let z = read_axis(&file, "/S1/z")?;
        let x = read_axis(&file, "/S1/x")?;
        let y = read_axis(&file, "/S1/y")?;

        let expected_shape = vec![z.len(), x.len(), y.len(), sensor_id.len()];
        if dataset.shape() != expected_shape {
            return Err(hdf5::Error::Internal(format!(
                "Unexpected shape for /S1/LT: got {:?}, expected {:?}",
                dataset.shape(),
                expected_shape,
            )));
        }
        if sensor_id.is_empty() {
            return Err(hdf5::Error::Internal(
                "The light table contains no S1 sensors".to_owned(),
            ));
        }
        let probs = dataset.read_raw::<f32>()?;

        Ok(Self {
            probs,
            sensor_id,
            z,
            x,
            y,
        })
    }

    pub fn get(&self, z: f32, x: f32, y: f32) -> &[f32] {
        let offset = self.offset(z, x, y);
        &self.probs[offset..offset + self.sensor_id.len()]
    }

    pub fn iter(&self, z: f32, x: f32, y: f32) -> impl Iterator<Item = LTprob> + '_ {
        self.sensor_id
            .iter()
            .zip(self.get(z, x, y).iter())
            .filter_map(|(&sensor_id, &prob)| {
                (prob > 0.0).then_some(LTprob {
                    sensor_id,
                    prob: prob as f64,
                })
            })
    }

    fn offset(&self, z: f32, x: f32, y: f32) -> usize {
        let z = nearest_bin(z, &self.z);
        let x = nearest_bin(x, &self.x);
        let y = nearest_bin(y, &self.y);
        ((z * self.x.len() + x) * self.y.len() + y) * self.sensor_id.len()
    }
}

impl S2LightTable {
    pub fn from_file(filename: &str) -> hdf5::Result<Self> {
        let file = hdf5::File::open(filename)?;
        let dataset = file.dataset("/S2/LT")?;
        let sensor_id = file.dataset("/S2/sensor_id")?.read_1d::<u16>()?.to_vec();
        let x = read_axis(&file, "/S2/x")?;
        let y = read_axis(&file, "/S2/y")?;

        let expected_shape = vec![x.len(), y.len(), sensor_id.len()];
        if dataset.shape() != expected_shape {
            return Err(hdf5::Error::Internal(format!(
                "Unexpected shape for /S2/LT: got {:?}, expected {:?}",
                dataset.shape(),
                expected_shape,
            )));
        }
        if sensor_id.is_empty() {
            return Err(hdf5::Error::Internal(
                "The light table contains no S2 sensors".to_owned(),
            ));
        }
        let probs = dataset.read_raw::<f32>()?;

        Ok(Self {
            probs,
            sensor_id,
            x,
            y,
        })
    }

    pub fn get(&self, x: f32, y: f32) -> &[f32] {
        let offset = self.offset(x, y);
        &self.probs[offset..offset + self.sensor_id.len()]
    }

    pub fn iter(&self, x: f32, y: f32) -> impl Iterator<Item = LTprob> + '_ {
        self.sensor_id
            .iter()
            .zip(self.get(x, y).iter())
            .filter_map(|(&sensor_id, &prob)| {
                (prob > 0.0).then_some(LTprob {
                    sensor_id,
                    prob: prob as f64,
                })
            })
    }

    fn offset(&self, x: f32, y: f32) -> usize {
        let x = nearest_bin(x, &self.x);
        let y = nearest_bin(y, &self.y);
        (x * self.y.len() + y) * self.sensor_id.len()
    }
}

fn read_axis(file: &hdf5::File, path: &str) -> hdf5::Result<Vec<f32>> {
    let axis = file.dataset(path)?.read_1d::<f32>()?.to_vec();
    if axis.is_empty() || axis.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(hdf5::Error::Internal(format!(
            "Axis dataset {path} is empty or not sorted"
        )));
    }
    Ok(axis)
}

fn nearest_bin(value: f32, axis: &[f32]) -> usize {
    let upper = axis.partition_point(|center| *center < value);
    match upper {
        0 => 0,
        n if n == axis.len() => n - 1,
        n => {
            let lower = n - 1;
            if (value - axis[lower]).abs() <= (axis[n] - value).abs() {
                lower
            } else {
                n
            }
        }
    }
}

impl DriftTable {
    pub fn from_file(filename: &str) -> hdf5::Result<Self> {
        let data = read_hdf5::<DriftMapPoint>(filename, "/Drift/Map")?;

        let mut map : HashMap<(u32, u32, u32), Vec<(Point2<f32>, f64)>> = HashMap::new();
        for p in data {
            map.entry( (p.z0.to_bits(), p.r0.to_bits(), p.t_ave.to_bits()) )
               .or_insert(Vec::with_capacity(100))
               .push( ( point![p.x1, p.y1]
                      , (p.n_dst as f64) / (p.n_src as f64)
                      )
                    );
        }

        let mut sources = Vec::with_capacity(map.len());
        let mut points  = Vec::with_capacity(map.len());
        let mut t_aves  = Vec::with_capacity(map.len());
        let mut probs   = Vec::with_capacity(map.len());

        for ((r, z, t_ave), v) in map {
            sources.push([ f32::from_bits(r), f32::from_bits(z) ]);
            t_aves.push(f32::from_bits(t_ave) as f64);
            let (pts, pbs) = v.into_iter().unzip();
            points.push(pts);
            probs .push(pbs);
        }

        let tree = ImmutableKdTree::new_from_slice(&sources);
        Ok(Self{points, t_aves, probs, tree})
    }

    pub fn get(&self, x: f32, y: f32, z: f32, n: usize, tau: f64) -> (Vec<Point2<f32>>, f64) {
        let rot = Rotation2::new(y.atan2(x));

        let r      = (x*x + y*y).sqrt();
        let index  = self.tree.nearest_one::<SquaredEuclidean>(&[z, r]).item as usize;
        let points = self.points.get(index).unwrap();
        let probs  = self.probs .get(index).unwrap();
        let t_ave  = self.t_aves.get(index).unwrap();

        let n = exp_survival_n(*t_ave, tau, n);

        let points = (0..n).filter_map(|_| choice_nonexhaustive(&points, &probs))
                           .map(|xy| rot * xy)
                           .collect();
        (points, *t_ave)
    }

}

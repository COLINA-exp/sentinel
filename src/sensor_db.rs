

use serde::Deserialize;

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Detector {
    Pcolina,
    Colina,
}

pub struct SensorDB {
    pub sensor_id : Vec<u16>,
    pub channel_id: Vec<u16>,
    pub gain      : Vec<f64>,
}

impl SensorDB {
    pub fn from_detector(detector: Detector) -> SensorDB {
        match detector {
            Detector::Pcolina => Self::pcolina(),
            Detector::Colina => Self::colina(),
        }
    }

    pub fn with_n_sipm_side(n_sipm_side: usize) -> SensorDB {
        let sensors_per_tile = n_sipm_side * n_sipm_side;
        let sensor_id = (0..5u16)
            .flat_map(|b| (0..sensors_per_tile).map(move |s| 1000 * b + s as u16))
            .collect::<Vec<_>>();
        let channel_id = (0..sensor_id.len()).map(|s| s as u16).collect();
        let gain = vec![1f64; sensor_id.len()];
        Self {
            sensor_id,
            channel_id,
            gain,
        }
    }

    pub fn pcolina() -> SensorDB {
        Self::with_n_sipm_side(5)
    }

    pub fn colina() -> SensorDB {
        Self::with_n_sipm_side(10)
    }

    pub fn get_index(&self, id: u16) -> Option<usize> {
        self.sensor_id.iter().position(|&sid| sid == id)
    }
}

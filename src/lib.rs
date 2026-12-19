//! Fuzzy C-Means clustering, written from scratch with `ndarray`.
//! The command-line program (`src/main.rs`) and the WebAssembly build (`wasm/`) both use it.

use ndarray::{Array1, Array2, ArrayView1};
#[cfg(feature = "rand")]
use ndarray::Axis;
#[cfg(feature = "rand")]
use ndarray_rand::RandomExt;
#[cfg(feature = "rand")]
use ndarray_rand::rand_distr::Uniform;

pub struct FuzzyCMeans {
    num_clusters: usize,
    fuzziness: f64,
    epsilon: f64,

    //data
    data: Array2<f64>, // X 


    //algo status 
    centers: Array2<f64>, // C
    memberships: Array2<f64>, // U
}

impl FuzzyCMeans {

    /// Random memberships, normalized per row, then a first center update.
    #[cfg(feature = "rand")]
    pub fn new(num_clusters: usize, fuzziness: f64, epsilon: f64, data: Array2<f64>) -> Self {
        let num_samples = data.nrows();
        let memberships = Self::initialize_memberships(num_samples, num_clusters);
        Self::with_memberships(num_clusters, fuzziness, epsilon, data, memberships)
    }

    /// Same as `new`, but starts from the given memberships (each row summing to 1).
    /// Used by the WebAssembly build, which has no system randomness.
    pub fn with_memberships(num_clusters: usize, fuzziness: f64, epsilon: f64, data: Array2<f64>, memberships: Array2<f64>) -> Self {
        let num_features = data.ncols();

        // Initialize centers
        let centers = Array2::<f64>::zeros((num_clusters, num_features));

        let mut s = FuzzyCMeans {
            num_clusters,
            fuzziness,
            epsilon,
            data,
            centers,
            memberships,
        };
        s.update_centers();

        s 
         

    }

    pub fn run(&mut self, max_iterations: usize) {
        for _ in 0..max_iterations {
            let max_delta = self.step();
            if max_delta < self.epsilon {
                break;
            }
        }
    }

    /// One iteration: update the centers, then the memberships.
    /// Returns the largest membership change.
    pub fn step(&mut self) -> f64 {
        let old_memberships = self.memberships.clone();

        self.update_centers();
        self.update_memberships();

        self.calculate_max_delta(&old_memberships)
    }

    #[cfg(feature = "rand")]
    fn initialize_memberships(num_samples: usize, num_clusters: usize) -> Array2<f64> {
        let mut memberships = Array2::random((num_samples, num_clusters), Uniform::new(0.0, 1.0).unwrap());
        for mut row in memberships.axis_iter_mut(Axis(0)) {
            let row_sum: f64 = row.sum();
            if row_sum > 0.0 {
                row /= row_sum;
            }
        }
        memberships
    }

    //getter methods
    pub fn centers(&self) -> &Array2<f64> {
        &self.centers
    }
    pub fn memberships(&self) -> &Array2<f64> {
        &self.memberships
    }

    //update methods
    fn update_centers(&mut self) {
        // Update cluster centers based on current memberships
        let num_clusters = self.num_clusters;
        let num_points = self.data.nrows();
        let num_features = self.data.ncols();
        // C_j = sum_i (u_ij^m * x_i) / sum_i (u_ij^m)
        for j in 0..num_clusters {

            // Initialize numerator and denominator
            let mut numerator = Array1::<f64>::zeros(num_features);
            let mut denominator = 0.0;

            // Iterate over all data points
            for i in 0..num_points {

                let u_ij = self.memberships[[i, j]]; // membership coefficient
                let weight  = u_ij.powf(self.fuzziness);  // weight = u_ij^m

                denominator += weight; // sum_i (u_ij^m)

                let weighted_point = &self.data.row(i) * weight; // u_ij^m * x_i

                numerator = &numerator + &weighted_point; // sum_i (u_ij^m * x_i)

            }
            
            if denominator > 0.0 { // Avoid division by zero
                
                let new_center_j = &numerator / denominator; // C_j

                self.centers.row_mut(j).assign(&new_center_j); // Update center j
            }
        }
    }


    fn update_memberships(&mut self) {
        // Update membership coefficients based on current centers
        let num_clusters = self.num_clusters;
        let num_points = self.data.nrows();

        let exponent = 2.0 / (self.fuzziness - 1.0);
        let dist_epsilon = 1e-9;
        
    

        for i in 0..num_points {

            let points_i = self.data.row(i);

            let mut distances = Vec::with_capacity(num_clusters);
            let mut zero_distance_found_at_j : Option<usize> = None;

    

            for j in 0..num_clusters {
                let new_center_j = self.centers.row(j);
                let  dist = Self::calculate_distance(&points_i, &new_center_j);
                
                if dist < dist_epsilon {
                    zero_distance_found_at_j = Some(j);
                } else {
                    distances.push(dist);
                }
            }
            
            if let Some(j_zero) = zero_distance_found_at_j {
                let mut memberships_row = self.memberships.row_mut(i);
                memberships_row.fill(0.0);
                memberships_row[j_zero] = 1.0;
                continue;
            }

            for j in 0..num_clusters {
                let mut denominator_sum = 0.0;
                let dist_ij = distances[j];

                for k in 0..num_clusters {
                    let dist_ik = distances[k];
                    let ratio = dist_ij / dist_ik;
                    denominator_sum += ratio.powf(exponent);
                }

                let u_ij = 1.0 / denominator_sum;

                self.memberships[[i, j]] = u_ij;
            }


        }

        
    }

    fn calculate_max_delta(&self, old_memberships: &Array2<f64>) -> f64 {
        let diffs = &self.memberships - old_memberships;
        diffs.mapv(|x| x.abs()).fold(0.0, |a, b| a.max(*b))
    }

    fn calculate_distance(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
        // Euclidean distance
        let diff = a - b;
        diff.dot(&diff).sqrt()
        
    }

}

/// Index of the cluster with the highest membership.
pub fn get_max_membership_index(membership_row: &ArrayView1<f64>) -> usize {
    membership_row
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

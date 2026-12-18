use fuzzy_c_means::{get_max_membership_index, FuzzyCMeans};
use ndarray::Array2;
use image::{DynamicImage, GenericImageView};

fn img_to_array(img: &DynamicImage) -> Array2<f64> {
    let rgb_img = img.to_rgb8();
    let (width, height) = rgb_img.dimensions();
    let mut data = Array2::<f64>::zeros(((width * height) as usize, 3));

    for (x, y, pixel) in rgb_img.enumerate_pixels() {
        let idx = (y * width + x) as usize;
        data[[idx, 0]] = pixel[0] as f64;
        data[[idx, 1]] = pixel[1] as f64;
        data[[idx, 2]] = pixel[2] as f64;
    }

    data
}
fn main() {
       use std::fs;
    use std::path::Path;

    println!("Fuzzy C-Means batch segmentation");

    let img_path = std::env::args().nth(1).unwrap_or_else(|| "assets/milky-way.jpg".to_string());
    let img = image::open(&img_path).expect("Failed to open image");
    let (width, height) = img.dimensions();
    let data = img_to_array(&img); // correction de la coquille

    println!("Image loaded: {}x{}", width, height);

    // Crée le dossier de sortie
    let out_dir = Path::new("fcm_outputs");
    fs::create_dir_all(out_dir).expect("Failed to create output directory");

    // 5 jeux de paramètres différents (k, fuzziness m, epsilon, max_iter)
    let params: Vec<(usize, f64, f64, usize)> = vec![
        (3, 1.5, 0.02, 100),
        (5, 2.0, 0.01, 100),
        (8, 2.5, 0.005, 150),
        (10, 2.0, 0.01, 120),
        (12, 1.8, 0.02, 80),
    ];

    for (idx, (k, m, eps, max_iter)) in params.iter().enumerate() {
        println!("Run {}: k={}, m={}, eps={}, max_iter={}", idx + 1, k, m, eps, max_iter);

        let mut fcm = FuzzyCMeans::new(*k, *m, *eps, data.clone());
        fcm.run(*max_iter);

        // Construire un nom de fichier sans points problématiques
        let m_str = format!("{}", m).replace('.', "p");
        let eps_str = format!("{}", eps).replace('.', "p");
        let filename = format!("seg_{:02}_k{}_m{}_eps{}_it{}.png", idx + 1, k, m_str, eps_str, max_iter);

        let out_path = out_dir.join(&filename);
        let out_path_str = out_path.to_str().expect("Invalid output path");

        save_segmented_image(&fcm, width, height, out_path_str);
        println!("Saved: {}", out_path_str);
    }

    println!("Batch segmentation completed. Outputs in {:?}", out_dir);
}





fn save_segmented_image(
    fcm: &FuzzyCMeans,
    width: u32,
    height: u32,
    output_path: &str,
) {

    let mut segmented_img = image::RgbImage::new(width, height);
    let centers = fcm.centers();
    let memberships = fcm.memberships();

    for (i, pixel_memberships) in memberships.rows().into_iter().enumerate() {
        let cluster_index = get_max_membership_index(&pixel_memberships);

        let center_color = centers.row(cluster_index);
        let r = center_color[0].round().clamp(0.0, 255.0) as u8;
        let g = center_color[1].round().clamp(0.0, 255.0) as u8;
        let b = center_color[2].round().clamp(0.0, 255.0) as u8;

        let x = (i % (width as usize)) as u32;
        let y = (i / (width as usize)) as u32;
        segmented_img.put_pixel(x, y, image::Rgb([r, g, b]));
    }

    segmented_img.save(output_path).expect("Failed to save segmented image");
    println!("Image segmentée sauvegardée sous : {}", output_path);
}
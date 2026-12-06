//! COCO's classes: the 80-index every model's rows carry here (YOLO's own
//! order), its names, and RF-DETR's 91-way head, which is indexed by COCO
//! category id (with gaps) instead.

pub const NAMES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

/// The category id of each 80-index.
const CATEGORY_IDS: [u8; 80] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
];

pub fn name(class: i32) -> &'static str {
    usize::try_from(class)
        .ok()
        .and_then(|i| NAMES.get(i))
        .copied()
        .unwrap_or("unknown")
}

/// The 80-index of a COCO category id; `None` for the ids no class has.
pub fn from_category(id: usize) -> Option<usize> {
    CATEGORY_IDS.iter().position(|&c| usize::from(c) == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_map_to_the_pipelines_classes() {
        let got: Vec<_> = [1, 3, 17, 18, 12, 0, 90].map(from_category).into();
        assert_eq!(
            got,
            vec![Some(0), Some(2), Some(15), Some(16), None, None, Some(79)]
        );
        assert_eq!(
            (name(0), name(2), name(15), name(16), name(99)),
            ("person", "car", "cat", "dog", "unknown")
        );
    }
}

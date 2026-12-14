from pathlib import Path

import pandas as pd
import yaml

from plots import plot_annotated_image


def load_class_names(data_dir):

    yaml_path = Path(data_dir) / "data.yaml"

    with yaml_path.open("r", encoding="utf-8") as file:
        metadata = yaml.safe_load(file)

    return dict(enumerate(metadata["names"]))


def index_dataset(data_dir):

    data_dir = Path(data_dir)

    splits = ["train", "valid", "test"]

    rows = []

    for split in splits:

        images_dir = data_dir / split / "images"
        labels_dir = data_dir / split / "labels"

        for image_path in sorted(images_dir.glob("*.jpg")):

            label_path = labels_dir / (image_path.stem + ".txt")

            rows.append({
                "image_id": image_path.stem,
                "filename": image_path.name,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "split": split,
                "label_exists": label_path.is_file()
            })

    return pd.DataFrame(rows)


def index_annotations(df_images, class_names):

    rows = []

    for image in df_images.itertuples(index=False):

        if not image.label_exists:
            continue

        label_path = Path(image.label_path)

        for line in label_path.read_text().splitlines():

            if not line.strip():
                continue

            class_id, x, y, w, h = line.split()

            class_id = int(class_id)

            rows.append({
                "image_id": image.image_id,
                "split": image.split,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "x_center": float(x),
                "y_center": float(y),
                "width": float(w),
                "height": float(h)
            })

    return pd.DataFrame(rows)

if __name__ == "__main__":

    data_dir = Path("data/raw")

    class_names = load_class_names(data_dir)

    df_images = index_dataset(data_dir)

    df_annotations = index_annotations(
        df_images,
        class_names
    )

    print("\n--- IMAGES ---")
    print(df_images.head())
    print(df_images.shape)

    print("\n--- ANNOTATIONS ---")
    print(df_annotations.head())
    print(df_annotations.shape)

    print("\n--- IMAGES PER SPLIT ---")
    print(df_images["split"].value_counts())

    print("\n--- ANNOTATIONS PER CLASS ---")
    print(df_annotations["class_name"].value_counts())

    annotation_counts = (
        df_annotations
        .groupby(["split", "image_id"])
        .size()
        .rename("n_annotations")
        .reset_index()
    )

    df_images = df_images.merge(
        annotation_counts,
        on=["split", "image_id"],
        how="left"
    )

    df_images.loc[
        df_images["label_exists"]
        & df_images["n_annotations"].isna(),
        "n_annotations"
    ] = 0

    df_images["n_annotations"] = (
        df_images["n_annotations"].astype("Int64")
    )

    print("\n--- ANNOTATIONS PER LABELLED IMAGE ---")

    print(
        df_images.loc[
            df_images["label_exists"],
            "n_annotations"
        ].value_counts().sort_index()
    )

    image = df_images[
        (df_images["split"] == "train")
        & (df_images["n_annotations"] > 0)
    ].iloc[1]

    annotations = df_annotations[
        (df_annotations["image_id"] == image["image_id"])
        & (df_annotations["split"] == image["split"])
    ]

    plot_annotated_image(
        image["image_path"],
        annotations
    )


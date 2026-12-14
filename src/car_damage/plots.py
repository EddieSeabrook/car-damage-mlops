import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


def plot_annotated_image(image_path, annotations):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        image_width, image_height = image.size

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.imshow(image)

        for annotation in annotations.itertuples(index=False):

            w = annotation.width * image_width
            h = annotation.height * image_height

            x = annotation.x_center * image_width - w / 2
            y = annotation.y_center * image_height - h / 2

            rectangle = Rectangle(
                (x, y),
                w,
                h,
                linewidth=2,
                edgecolor="red",
                facecolor="none"
            )

            ax.add_patch(rectangle)

            ax.text(
                x,
                y,
                annotation.class_name,
                color="white",
                backgroundcolor="red"
            )

        ax.axis("off")

        plt.show()
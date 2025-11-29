# Goal: Load image and label data from binary files
import numpy as np

# Loads image and label data from binary files
def load_images(image_file, num_images, width, height):

    images = [] # Create an empty Python list to store images before converting to numpy

    # Open the image file in read mode
    with open(image_file, 'r') as f:
        # Read all lines into memory at once
        lines = f.readlines()

    # The file MUST contain exactly num_images * height lines,
    # because each image consists of 'height' rows.
    expected_lines = num_images * height

    # If the file contains fewer lines, something is wrong.
    if len(lines) < expected_lines:
        raise ValueError(
            f"Not enough lines in {image_file}: "
            f"expected at least {expected_lines}, got {len(lines)}"
        )
    
    # This index tracks which line of the file we're currently reading.
    idx = 0

    for i in range(num_images):

        # Temporary list to hold this image's rows
        img_rows = []

        # Loop over each row in the ASCII image
        for i in range(height):

            # Take one line from the file and remove the newline character
            line = lines[idx].rstrip('\n')
            # Move to the next line for the next iteration
            idx += 1

            # If a line is too short, pad it with spaces
            if len(line) < width:
                line = line + ' ' * (width - len(line))

            # If it's too long, trim it
            elif len(line) > width:
                line = line[:width]

            # Convert each character into a numerical pixel:
            # space → 0; anything else → 1
            row = [0 if ch == ' ' else 1 for ch in line]

            # Add this processed row to the image
            img_rows.append(row)

        # Finished reading one full image → add it to the list
        images.append(img_rows)

    # Convert the list of images into a numpy array
    # Shape will be (num_images, height, width)
    return np.array(images, dtype=np.int8)


def load_labels(label_file, num_images):
    """
    Reads the label file (one label per line)
    and returns them as a numpy array of integers.
    """

    # List to hold labels before converting to numpy
    labels = []

    # Open the label file
    with open(label_file, 'r') as f:

        # Enumerate: gives us both line index and line content
        for i, line in enumerate(f):

            # Stop once we've read the expected number of labels
            if i >= num_images:
                break

            # Remove whitespace/newlines
            label_str = line.strip()

            # Skip empty lines if any exist (just in case)
            if label_str == '':
                continue

            # Convert string → int and store in list
            labels.append(int(label_str))

    # If we got too few labels, something is wrong
    if len(labels) < num_images:
        raise ValueError(
            f"Not enough labels in {label_file}: "
            f"expected {num_images}, got {len(labels)}"
        )

    # Return only the number of labels we need,
    # as a numpy array of type int32
    return np.array(labels[:num_images], dtype=np.int32)



      
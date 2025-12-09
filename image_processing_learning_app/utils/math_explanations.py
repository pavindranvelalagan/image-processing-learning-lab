"""HTML snippets for the Learn Panel keyed by operation."""

EXPLANATIONS = {
    "grayscale": """
    <h3>Convert to Grayscale</h3>
    <p><b>Intuition:</b> Collapse RGB channels into one intensity plane.</p>
    <p><b>Math:</b> Y = 0.299R + 0.587G + 0.114B</p>
    <p><b>Applications:</b> Pre-processing for many vision tasks.</p>
    <p><b>Code:</b> cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)</p>
    <p><b>CO543:</b> Fundamentals of image representation.</p>
    """,
    "crop": """
    <h3>Crop</h3>
    <p>Select a sub-rectangle of the image using pixel coordinates.</p>
    <p>Useful for focusing on a region of interest.</p>
    """,
    "resize": """
    <h3>Resize / Shrink</h3>
    <p>Scales the image with interpolation (nearest, bilinear, bicubic).</p>
    <p>Part of geometric transformations in CO543 labs.</p>
    """,
    "rotate": """
    <h3>Rotate</h3>
    <p>Applies an affine transform around the image center.</p>
    """,
    "flip": """
    <h3>Flip</h3>
    <p>Mirrors the image horizontally, vertically, or both.</p>
    """,
    "translate": """
    <h3>Translate</h3>
    <p>Shifts the image by (tx, ty) using affine transform.</p>
    """,
    "interpolate": """
    <h3>Interpolation</h3>
    <p>Nearest neighbor, bilinear, and bicubic resampling demonstrations.</p>
    """,
    "negative": """
    <h3>Negative</h3>
    <p>Maps intensity r to s = L-1 - r.</p>
    """,
    "brightness": """
    <h3>Brightness Adjustment</h3>
    <p>Add or subtract a constant offset to all pixels.</p>
    """,
    "contrast": """
    <h3>Contrast Stretching</h3>
    <p>Linearly stretches input intensities between chosen percentiles.</p>
    """,
    "log": """
    <h3>Log Transform</h3>
    <p>Enhances dark regions: s = c * log(1 + r).</p>
    """,
    "gamma": """
    <h3>Gamma Correction</h3>
    <p>Power-law mapping s = c * r^gamma. Gamma &lt; 1 brightens, &gt; 1 darkens.</p>
    """,
    "bitplane": """
    <h3>Bit-plane Slicing</h3>
    <p>Visualizes contribution of each bit to the image (0 = LSB, 7 = MSB).</p>
    """,
    "histogram": """
    <h3>Histogram</h3>
    <p>Shows pixel intensity distribution (PDF) and cumulative (CDF).</p>
    """,
    "hist_eq": """
    <h3>Histogram Equalization</h3>
    <p>Redistributes intensities so the CDF is close to uniform, improving contrast.</p>
    """,
    "hist_match": """
    <h3>Histogram Matching</h3>
    <p>Maps intensities so the output histogram matches a reference image.</p>
    """,
    "hist_local": """
    <h3>Local Histogram (CLAHE)</h3>
    <p>Applies contrast limited adaptive hist eq region-wise.</p>
    """,
    "mean": "<h3>Mean Filter</h3><p>Averaging kernel smooths noise but blurs edges.</p>",
    "gaussian": "<h3>Gaussian Filter</h3><p>Weighted smoothing using Gaussian kernel; preserves edges better than mean.</p>",
    "median": "<h3>Median Filter</h3><p>Good for salt-and-pepper noise; replaces pixel with neighborhood median.</p>",
    "minmax": "<h3>Min/Max Filter</h3><p>Morphological style filters to shrink/expand bright regions.</p>",
    "laplacian": "<h3>Laplacian Sharpen</h3><p>Second derivative highlights rapid intensity change; added back for sharpening.</p>",
    "gradients": "<h3>Gradient Filters</h3><p>Sobel/Prewitt approximate first derivatives; magnitude shows edges.</p>",
    "custom_kernel": "<h3>Custom Convolution</h3><p>Enter your own 3x3 kernel to explore convolution vs correlation.</p>",
    "manual_thresh": "<h3>Manual Threshold</h3><p>Binary segmentation using a user-chosen cutoff.</p>",
    "otsu": "<h3>Otsu Threshold</h3><p>Automatically finds threshold minimizing intra-class variance.</p>",
    "edges": "<h3>Edge Detection</h3><p>Sobel, Prewitt, Roberts, Laplacian operators extract boundaries.</p>",
    "region_grow": "<h3>Region Growing</h3><p>Starts from a seed and adds neighboring pixels within tolerance.</p>",
    "split_merge": "<h3>Region Split/Merge</h3><p>Quad-tree splits high-variance areas and merges similar regions.</p>",
    "kmeans_pixels": "<h3>K-Means Pixels</h3><p>Cluster pixels in RGB space to form segmentation.</p>",
    "kmeans_feature": "<h3>K-Means Feature Space</h3><p>Uses position + intensity features to visualize clustering errors.</p>",
    "ann_train": "<h3>ANN on MNIST</h3><p>Fully-connected classifier to illustrate basic pattern recognition.</p>",
    "cnn_train": "<h3>CNN on MNIST</h3><p>Small convnet showing learned spatial features.</p>",
    "cnn_kernels": "<h3>Kernel Visuals</h3><p>Common 3x3 kernels for edge/blur/sharpen.</p>",
    "cnn_features": "<h3>Feature Maps</h3><p>Passes image through shallow conv layer and visualizes responses.</p>",
    "fft": "<h3>FFT Spectrum</h3><p>Magnitude spectrum via 2D DFT; center shifted for readability.</p>",
    "ideal_filter": "<h3>Ideal LPF/HPF</h3><p>Hard cutoff in frequency domain; illustrates ringing artifacts.</p>",
    "gauss_filter": "<h3>Gaussian LPF/HPF</h3><p>Smoother roll-off avoids ringing; parameterized by sigma.</p>",
    "butter_filter": "<h3>Butterworth LPF/HPF</h3><p>Order controls transition sharpness between pass and stop bands.</p>",
    "ifft": "<h3>Inverse FFT</h3><p>Reconstructs spatial image from filtered spectrum.</p>",
}


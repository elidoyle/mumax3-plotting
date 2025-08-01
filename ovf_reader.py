import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import os
from scipy.ndimage import gaussian_filter, convolve
from noise import pnoise2, pnoise3

from scipy.signal.windows import gaussian
from PIL import Image

def gaussian_filter_kernel_2d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """
    Generate a 2D Gaussian filter kernel, matching the internal filter used by
    scipy.ndimage.gaussian_filter for a given sigma and truncate.

    Parameters:
        sigma (float): Standard deviation of the Gaussian.
        truncate (float): Truncate the filter at this many standard deviations.

    Returns:
        kernel (2D np.ndarray): The normalized 2D Gaussian filter kernel.
    """
    radius = int(truncate * sigma + 0.5)
    size = 2 * radius + 1

    # Create 1D Gaussian window
    g = gaussian(size, std=sigma)
    g /= g.sum()

    # Make 2D kernel using outer product
    kernel = np.outer(g, g)
    kernel /= kernel.sum()  # Normalize again for safety

    return kernel



def gaussian_kernel(sigma: float) -> np.ndarray:
    """
    Create a 2D Gaussian kernel.
    
    Parameters:
    - size: int, size of the kernel (must be odd)
    - sigma: float, standard deviation of the Gaussian
    
    Returns:
    - kernel: 2D numpy array of shape (size, size)
    """
    radius = round(4 * sigma) / 2
    size = 2*radius + 1

    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)  # Normalize
    return kernel * (xx < -radius/3)# * (yy < 0)



# Function to generate Perlin noise
def generate_perlin_noise_2d(shape, scale=10.0, octaves=1, persistence=0.5, lacunarity=2.0, seed=None):
    height, width = shape
    noise_array = np.zeros((height, width))
    if seed is None:
        seed = np.random.randint(0, 100)

    for i in range(height):
        for j in range(width):
            noise_array[i][j] = pnoise2(i / scale,
                                        j / scale,
                                        octaves=octaves,
                                        persistence=persistence,
                                        lacunarity=lacunarity,
                                        repeatx=width,
                                        repeaty=height,
                                        base=seed)
    return noise_array

# Function to generate 3D Perlin noise
def generate_perlin_noise_3d(shape, scale=10.0, octaves=1, persistence=0.5, lacunarity=2.0, seed=None):
    depth, height, width = shape
    noise_array = np.zeros((depth, height, width))
    if seed is None:
        seed = np.random.randint(0, 100)

    for z in range(depth):
        for y in range(height):
            for x in range(width):
                noise_array[z][y][x] = pnoise3(x / scale,
                                               y / scale,
                                               z / scale,
                                               octaves=octaves,
                                               persistence=persistence,
                                               lacunarity=lacunarity,
                                               repeatx=width,
                                               repeaty=height,
                                               repeatz=depth,
                                               base=seed)
    return noise_array

class Header:
    def __init__(self, xnodes, ynodes, znodes, xstepsize, ystepsize, zstepsize, xmin, ymin, zmin, xmax, ymax, zmax):
        self.xnodes = xnodes
        self.ynodes = ynodes
        self.znodes = znodes
        self.xstepsize = xstepsize
        self.ystepsize = ystepsize
        self.zstepsize = zstepsize
        self.xmin = xmin
        self.ymin = ymin
        self.zmin = zmin
        self.xmax = xmax
        self.ymax = ymax
        self.zmax = zmax
        self.R0 = round(xmax * 1e9)
        self.R1 = round(ymax * 1e9)
    
    def __repr__(self):
        return str(self.__dict__)

def load_npz_with_coords(filepath):
    data = np.load(filepath)['data']
    f = open(os.path.join(os.path.dirname(filepath), "header.txt"), "r")
    lines = f.readlines()
    f.close()

    # Extract mesh info
    xnodes = ynodes = znodes = None
    xstepsize = ystepsize = zstepsize = None
    xmin = ymin = zmin = 0.0  # Default origin if not specified
    xmax = ymax = zmax = 0.0

    for line in lines:
        if line.startswith("#"):
            if "xnodes" in line:
                xnodes = int(line.split(":")[1])
            elif "ynodes" in line:
                ynodes = int(line.split(":")[1])
            elif "znodes" in line:
                znodes = int(line.split(":")[1])
            elif "xstepsize" in line:
                xstepsize = float(line.split(":")[1])
            elif "ystepsize" in line:
                ystepsize = float(line.split(":")[1])
            elif "zstepsize" in line:
                zstepsize = float(line.split(":")[1])
            elif "xmin" in line:
                xmin = float(line.split(":")[1])
            elif "ymin" in line:
                ymin = float(line.split(":")[1])
            elif "zmin" in line:
                zmin = float(line.split(":")[1])
            elif "xmax" in line:
                xmax = float(line.split(":")[1])
            elif "ymax" in line:
                ymax = float(line.split(":")[1])
            elif "zmax" in line:
                zmax = float(line.split(":")[1])
        elif line.strip() == "# Begin: Data Text":
            break  # Stop parsing header

    if None in (xnodes, ynodes, znodes, xstepsize, ystepsize, zstepsize):
        raise ValueError("Missing required mesh info in header.")

    header = Header(xnodes, ynodes, znodes, xstepsize, ystepsize, zstepsize, xmin, ymin, zmin, xmax, ymax, zmax)
    # Generate coordinates
    x = xmin + np.arange(xnodes) * xstepsize
    y = ymin + np.arange(ynodes) * ystepsize
    z = zmin + np.arange(znodes) * zstepsize
    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    coords = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1)  # shape: (N, 3)

    if data.shape[1] != coords.shape[0]:
        raise ValueError("Mismatch between number of grid points and field data.")

    return coords, data, header

def load_ovf_text_with_coords(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()

    # Extract mesh info
    xnodes = ynodes = znodes = None
    xstepsize = ystepsize = zstepsize = None
    xmin = ymin = zmin = 0.0  # Default origin if not specified
    xmax = ymax = zmax = 0.0

    for line in lines:
        if line.startswith("#"):
            if "xnodes" in line:
                xnodes = int(line.split(":")[1])
            elif "ynodes" in line:
                ynodes = int(line.split(":")[1])
            elif "znodes" in line:
                znodes = int(line.split(":")[1])
            elif "xstepsize" in line:
                xstepsize = float(line.split(":")[1])
            elif "ystepsize" in line:
                ystepsize = float(line.split(":")[1])
            elif "zstepsize" in line:
                zstepsize = float(line.split(":")[1])
            elif "xmin" in line:
                xmin = float(line.split(":")[1])
            elif "ymin" in line:
                ymin = float(line.split(":")[1])
            elif "zmin" in line:
                zmin = float(line.split(":")[1])
            elif "xmax" in line:
                xmax = float(line.split(":")[1])
            elif "ymax" in line:
                ymax = float(line.split(":")[1])
            elif "zmax" in line:
                zmax = float(line.split(":")[1])
        elif line.strip() == "# Begin: Data Text":
            break  # Stop parsing header

    if None in (xnodes, ynodes, znodes, xstepsize, ystepsize, zstepsize):
        raise ValueError("Missing required mesh info in header.")

    header = Header(xnodes, ynodes, znodes, xstepsize, ystepsize, zstepsize, xmin, ymin, zmin, xmax, ymax, zmax)
    # Generate coordinates
    x = xmin + np.arange(xnodes) * xstepsize
    y = ymin + np.arange(ynodes) * ystepsize
    z = zmin + np.arange(znodes) * zstepsize
    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    coords = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1)  # shape: (N, 3)

    # Find data block
    data_start = lines.index("# Begin: Data Text\n") + 1
    data_end = lines.index("# End: Data Text\n")

    # Load vector field data
    data_lines = lines[data_start:data_end]
    field = np.array([list(map(float, line.split())) for line in data_lines])  # shape: (N, 3)

    if field.shape[0] != coords.shape[0]:
        raise ValueError("Mismatch between number of grid points and field data.")

    return coords, field, header

def convertFieldToImage(field_arr, znodes=2, xnodes=300, ynodes=300):
    return field_arr.reshape((znodes, ynodes, xnodes, 3))

def plotDifference(field1, field2, coords1, coords2, zlayer=0, savefolder="/Users/eli/CWRU/Berezovsky Lab/", filename="default.png", blur=True, sigma=10.0, addNoise=False):
    diff = np.zeros(field1.shape)
    for i in range(len(coords1)):
        diff[i] = field1[i,:] - field2[i,:]

    # diff = fieldneg1mT
    diff_reshaped = convertFieldToImage(diff)

    # Pick z = 0 slice (first layer)
    diff_slice = diff_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)

    if addNoise:
        # noise = np.random.uniform(low=-2e5, high=2e5, size=diff_slice.shape)
        print(diff_slice[:,:,0].max())
        noise = 2.5e5 * generate_perlin_noise_3d(diff_slice.shape, scale=30, octaves=4, persistence=0.6, seed=1)
        print(f"S/N: {diff_slice[:,:,0].max() / noise[:,:,0].max()}")
        diff_slice = diff_slice + noise

        

    # Plot X and Y components
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    
    
    # X component
    Xnorm = TwoSlopeNorm(0,-diff_slice[:, :, 0].max(), diff_slice[:, :, 0].max())
    im0 = axs[0].imshow(diff_slice[:, :, 0], origin='lower', cmap='bwr', norm=Xnorm)
    if blur:
        im0 = axs[0].imshow(gaussian_filter(diff_slice[:, :, 0], sigma=sigma), origin='lower', cmap='bwr', norm=Xnorm)
    axs[0].set_title("ΔMx (x-component difference)")
    axs[0].set_aspect('equal')
    plt.colorbar(im0, ax=axs[0])

    # Y component
    Ynorm = TwoSlopeNorm(0,-diff_slice[:, :, 1].max(), diff_slice[:, :, 1].max())
    im1 = axs[1].imshow(diff_slice[:, :, 1], origin='lower', cmap='bwr', norm=Ynorm)
    if blur:
        im1 = axs[1].imshow(gaussian_filter(diff_slice[:, :, 1], sigma=sigma), origin='lower', cmap='bwr', norm=Ynorm)
    axs[1].set_title("ΔMy (y-component difference)")
    axs[1].set_aspect('equal')
    plt.colorbar(im1, ax=axs[1])

    Znorm = TwoSlopeNorm(0,-8e5, 8e5)
    im2 = axs[2].imshow(diff_slice[:, :, 2], origin='lower', cmap='bwr', norm=Znorm)
    if blur:
        im2 = axs[2].imshow(gaussian_filter(diff_slice[:, :, 2], sigma=sigma), origin='lower', cmap='bwr', norm=Znorm)
    axs[2].set_title("ΔMz (z-component difference)")
    axs[2].set_aspect('equal')
    plt.colorbar(im2, ax=axs[2])

    plt.savefig(os.path.join(savefolder, filename))
    plt.tight_layout()
    plt.show()
    # plt.close()

def plotDifference2(field1, field2, coords1, coords2, zlayer=0, savefolder="/Users/eli/CWRU/Berezovsky Lab/", filename="default.png", blur=True, sigma=10.0, addNoise=False, SN_ratio=4, perlinScale=30, perlinOctaves=4, perlinPersistence=0.6):
    diff = np.zeros(field1.shape)
    for i in range(len(coords1)):
        diff[i] = field1[i,:] - field2[i,:]

    # diff = fieldneg1mT
    # diff_reshaped = convertFieldToImage(diff)
    field1_reshaped = convertFieldToImage(field1)
    field2_reshaped = convertFieldToImage(field2)

    # Pick z = 0 slice (first layer)
    # diff_slice = diff_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)
    field1_slice = field1_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)
    field2_slice = field2_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)

    if addNoise:
        SN_ratio = SN_ratio

        noise1 = generate_perlin_noise_3d(field1_slice.shape, scale=perlinScale, octaves=perlinOctaves, persistence=perlinPersistence, seed=1)
        noise1 = (field1.max() / SN_ratio) * noise1

        noise2 = generate_perlin_noise_3d(field2_slice.shape, scale=perlinScale, octaves=perlinOctaves, persistence=perlinPersistence, seed=2)
        noise2 = (field2.max() / SN_ratio) * noise2

        field1_slice = field1_slice + noise1
        field2_slice = field2_slice + noise2

    diff_slice = field1_slice - field2_slice


    # Plot X and Y components
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # X component
    X = diff_slice[:, :, 0]
    if blur:
        X = gaussian_filter(X, sigma=sigma)
    biggestValueX = max(abs(X.min()), abs(X.max()))
    Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
    im0 = axs[0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
    axs[0].set_title("ΔMx (x-component difference)")
    axs[0].set_aspect('equal')
    plt.colorbar(im0, ax=axs[0])

    # Y component
    Y = diff_slice[:, :, 1]
    if blur:
        Y = gaussian_filter(Y, sigma=sigma)
    biggestValueY = max(abs(Y.min()), abs(Y.max()))
    Ynorm = TwoSlopeNorm(0,-biggestValueY, biggestValueY)
    im1 = axs[1].imshow(Y, origin='lower', cmap='bwr', norm=Ynorm)
    axs[1].set_title("ΔMy (y-component difference)")
    axs[1].set_aspect('equal')
    plt.colorbar(im1, ax=axs[1])

    # Z component
    Z = diff_slice[:, :, 2]
    if blur:
        Z = gaussian_filter(Z, sigma=sigma)
    biggestValueZ = max(abs(Z.min()), abs(Z.max()))
    Znorm = TwoSlopeNorm(0,-biggestValueZ, biggestValueZ)
    im2 = axs[2].imshow(Z, origin='lower', cmap='bwr', norm=Znorm)
    axs[2].set_title("ΔMz (z-component difference)")
    axs[2].set_aspect('equal')
    plt.colorbar(im2, ax=axs[2])

    plt.savefig(os.path.join(savefolder, filename))
    plt.tight_layout()
    plt.show()
    # plt.close()


def plotDifference3_poster(field1, field2, coords1, coords2, header1:Header, header2:Header, zlayer=0, suptitle=None, suptitle_fontsize=20, savefolder="/Users/eli/CWRU/Berezovsky Lab/", filename="default.png", padwidth_pixels=50, x_padwidth_pixels=None, y_padwidth_pixels=None, blur=True, sigma=50.0, half=False, addNoise=False, SN_ratio=4, perlinScale=30, perlinOctaves=4, perlinPersistence=0.6, perlinSeed1=0, perlinSeed2=0, show=False, figsize=(10,8), plot_reflectivity=False, reflectivity_image_path=None):
    """
    Plot field1-field2 from data in .ovf files

    Parameters:
        field1 (np.ndarray): Field 1, first item returned from calling load_ovf_text_with_coords on first .ovf file
        field2 (np.ndarray): Field 2, first item returned from calling load_ovf_text_with_coords on second .ovf file
        coords1 (np.ndarray): Coordinates of field1, second item returned from calling load_ovf_text_with_coords on first .ovf file
        coords2 (np.ndarray): Coordinates of field2, second item returned from calling load_ovf_text_with_coords on second .ovf file
        header1 (Header): Header of field1 .ovf file, third item returned from calling load_ovf_text_with_coords on first .ovf file
        header2 (Header): Header of field2 .ovf file, second item returned from calling load_ovf_text_with_coords on second .ovf file
        zlayer (int, optional): Z layer to use, default 0

        suptitle (str, optional): Title of figure, default None
        suptitle_fontsize (int, optional): Font size for suptitle, default 20
        savefolder (str, optional): Folder of where to save the outputted figure, default "./"
        filename (str, optional): Filename of figure, default "default.png"

        padwidth_pixels (int, optional): Total number of pixels to pad on each of x and y axes (so that all of resulting blur is within figure), default 50
        x_padwidth_pixels (int, optional): Used if a unique padding is wanted for x axis, default None
        y_padwidth_pixels (int, optional): Used if a unique padding is wanted for y axis, default None

        blur (bool, optional): If True, apply blurring as if measured with MOKE, default True
        sigma (float, optional): Standard deviation of the Gaussian that represents the beam, beam diameter = 4*sigma, default 50.0
        half (bool, optional): If True, use half of the beam, default False

        addNoise (bool, optional): If True, add perlin noise, default False
        SN_ratio (float, optional): SNR of the perlin noise, default 4
        perlinScale (int, optional): Perlin scale factor, default 30
        perlinOctaves (int, optional): Octaves of perlin, default 4
        perlinPersistence (float, optional): Perlin persistence, default 0.6
        perlinSeed1 (int, optional): Seed of perlin noise for field1, default 0
        perlinSeed2 (int, optional): Seed of perlin noise for field2, default 0

        show (bool, optional): Show figure, default True
        figsize (tuple, optional): Figure size in inches, default (10,8)
        plot_reflectivity (bool, optional): Plot reflectivity, default False
        reflectivity_image_path (str, optional): Path to image to use for reflectivity, default None

    Returns:
        diff_slice_orig, diff_slice, X
        diff_slice_orig (2D np.array): The difference between field1 and field2 before noise and/or blur
        diff_slice (2D np.array): The difference between field1 and field2 after noise and/or blur; what is plotted
    """
    field1_reshaped = convertFieldToImage(field1, znodes=header1.znodes, xnodes=header1.xnodes, ynodes=header1.ynodes)
    field2_reshaped = convertFieldToImage(field2, znodes=header2.znodes, xnodes=header2.xnodes, ynodes=header2.ynodes)

    # Pick z = 0 slice (first layer)
    field1_slice = field1_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)
    field2_slice = field2_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)

    if x_padwidth_pixels is None:
        x_padwidth_pixels = padwidth_pixels

    if y_padwidth_pixels is None:
        y_padwidth_pixels = padwidth_pixels

    pad_width = ((y_padwidth_pixels,y_padwidth_pixels), (x_padwidth_pixels,x_padwidth_pixels), (0,0))
    field1_slice = np.pad(field1_slice, pad_width=pad_width, mode='constant', constant_values=0)
    field2_slice = np.pad(field2_slice, pad_width=pad_width, mode='constant', constant_values=0)


    field1_slice_orig = field1_slice.copy()
    field2_slice_orig = field2_slice.copy()

    diff_slice_orig = field1_slice_orig - field2_slice_orig

    if addNoise:
        # noise1 = np.random.uniform(size=field1_slice.shape)
        # noise2 = np.random.uniform(size=field2_slice.shape)


        noise1 = generate_perlin_noise_3d(field1_slice.shape, scale=perlinScale, octaves=perlinOctaves, persistence=perlinPersistence, seed=perlinSeed1)
        noise1 = (field1.max() / SN_ratio) * noise1

        noise2 = generate_perlin_noise_3d(field2_slice.shape, scale=perlinScale, octaves=perlinOctaves, persistence=perlinPersistence, seed=perlinSeed2)
        noise2 = (field2.max() / SN_ratio) * noise2

        noise1[:,:,2] = np.zeros(noise1[:,:,2].shape)
        noise2[:,:,2] = np.zeros(noise2[:,:,2].shape)

        field1_slice = field1_slice + noise1
        field2_slice = field2_slice + noise2

    diff_slice = field1_slice - field2_slice


    # Plot X and Y components
    fig, axs = plt.subplots(1, 4, figsize=figsize)#figsize=(18, 4))#, sharex=True, sharey=True)
    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=suptitle_fontsize)

    labelpad=8

    # X component
    X = diff_slice[:, :, 0]
    if blur:
        if half:
            X = convolve(X, gaussian_kernel(sigma))
        else:
            X = gaussian_filter(X, sigma=sigma)
    biggestValueX = max(abs(X.min()), abs(X.max()))
    Xnorm = Normalize()
    if biggestValueX != 0:
        Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
    im0 = axs[0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
    axs[0].set_title("ΔMx")# and noise)")
    axs[0].set_aspect('equal')
    Xcb = fig.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)
    Xcb.set_label("∆Mx", rotation=270, labelpad=labelpad)

    # Y component
    Y = diff_slice[:, :, 1]
    if blur:
        Y = gaussian_filter(Y, sigma=sigma)
        # Y = gaussian_filter_kernel_2d(sigma)
    biggestValueY = max(abs(Y.min()), abs(Y.max()))
    Ynorm = Normalize()
    if biggestValueY != 0:
        Ynorm = TwoSlopeNorm(0,-biggestValueY, biggestValueY)
    im1 = axs[1].imshow(Y, origin='lower', cmap='bwr', norm=Ynorm)
    axs[1].set_title("ΔMy")# and noise)")
    axs[1].set_aspect('equal')
    Ycb = fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)
    Ycb.set_label("∆My", rotation=270, labelpad=labelpad)

    # Z component
    Z = diff_slice[:, :, 2]
    if blur:
        Z = gaussian_filter(Z, sigma=sigma)
    biggestValueZ = max(abs(Z.min()), abs(Z.max()))
    Znorm = Normalize()
    if biggestValueZ != 0:
        Znorm = TwoSlopeNorm(0,-biggestValueZ, biggestValueZ)
    im2 = axs[2].imshow(Z, origin='lower', cmap='bwr', norm=Znorm)
    axs[2].set_title("ΔMz")# and/or noise)")
    axs[2].set_aspect('equal')
    Zcb = fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)
    Zcb.set_label("∆Mz", rotation=270, labelpad=labelpad)



    # Load the RGBA image
    image = Image.open(reflectivity_image_path).convert("L")  # "L" mode is (8-bit pixels, black and white)

    # Convert to grayscale
    ref = np.array(image)
    # ref = grayscale_image


    # ref = plt.imread("/Users/eli/Desktop/2um_squircle_graph.png")

    ref_padded = np.pad(ref, pad_width=((y_padwidth_pixels,y_padwidth_pixels), (x_padwidth_pixels,x_padwidth_pixels)), mode='constant', constant_values=0)
    if blur:
        ref_padded = gaussian_filter(ref_padded, sigma=sigma)
    biggestValueRef = np.max(ref_padded)
    ref_padded = ref_padded / biggestValueRef

    refNorm = Normalize()
    im3 = axs[3].imshow(ref_padded, origin='lower', cmap='Greys_r', norm=refNorm)
    axs[3].set_title("Reflectivity")
    axs[3].set_aspect('equal')
    refcb = fig.colorbar(im3, ax=axs[3], fraction=0.046, pad=0.04)
    refcb.set_label("reflectivity", rotation=270, labelpad=labelpad+4)

    for cb in [Xcb, Ycb, Zcb, refcb]:
        cb.ax.tick_params(labelsize=6)


    extent = [-header1.R0, header1.R0, -header1.R1, header1.R1]
    xrange = header1.R0/2 + (x_padwidth_pixels * round(header1.xstepsize * 1e9))
    yrange = header1.R1/2 + (y_padwidth_pixels * round(header1.ystepsize * 1e9))
    extent = [-xrange, xrange, -yrange, yrange]
    im0.set_extent(extent)
    im1.set_extent(extent)
    im2.set_extent(extent)
    im3.set_extent(extent)

    for ax in axs.flatten():
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
        ax.tick_params(axis='both', which='both', labelbottom=True, labelleft=True, labelsize=6)
        # ax.set_aspect('equal', adjustable='box')

    # plt.tight_layout(pad=10)
    plt.subplots_adjust(wspace=0.8, hspace=0, left=0.07, right=0.93, bottom=0.1, top=0.9)

    count = 1
    while os.path.exists(os.path.join(savefolder, filename)):
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{count}{ext}"
        count += 1
    plt.savefig(os.path.join(savefolder, filename))
    if show:
        plt.show()

    plt.close("all")
    return diff_slice_orig, diff_slice, X

def plotDifference3(field1, field2, coords1, coords2, header1:Header, header2:Header, zlayer=0, suptitle=None, suptitle_fontsize=20, savefolder="./", filename="default.png", padwidth_pixels=50, x_padwidth_pixels=None, y_padwidth_pixels=None, blur=True, sigma=10.0, half=False, addNoise=False, SN_ratio=4, perlinScale=30, perlinOctaves=4, perlinPersistence=0.6, perlinSeed1=None, perlinSeed2=None, figsize=(18,8), show=False):
    """
    Plot field1-field2 from data in .ovf files

    Parameters:
        field1 (np.ndarray): Field 1, first item returned from calling load_ovf_text_with_coords on first .ovf file
        field2 (np.ndarray): Field 2, first item returned from calling load_ovf_text_with_coords on second .ovf file
        coords1 (np.ndarray): Coordinates of field1, second item returned from calling load_ovf_text_with_coords on first .ovf file
        coords2 (np.ndarray): Coordinates of field2, second item returned from calling load_ovf_text_with_coords on second .ovf file
        header1 (Header): Header of field1 .ovf file, third item returned from calling load_ovf_text_with_coords on first .ovf file
        header2 (Header): Header of field2 .ovf file, second item returned from calling load_ovf_text_with_coords on second .ovf file
        zlayer (int, optional): Z layer to use, default 0

        suptitle (str, optional): Title of figure, default None
        suptitle_fontsize (int, optional): Font size for suptitle, default 20

        savefolder (str, optional): Folder of where to save the outputted figure, default "./"
        filename (str, optional): Filename of figure, default "default.png"

        padwidth_pixels (int, optional): Total number of pixels to pad on each of x and y axes (so that all of resulting blur is within figure), default 50
        x_padwidth_pixels (int, optional): Used if a unique padding is wanted for x axis, default None
        y_padwidth_pixels (int, optional): Used if a unique padding is wanted for y axis, default None

        blur (bool, optional): If True, apply blurring as if measured with MOKE, default True
        sigma (float, optional): Standard deviation of the Gaussian that represents the beam, beam diameter = 4*sigma, default 50.0
        half (bool, optional): If True, use half of the beam, default False

        addNoise (bool, optional): If True, add perlin noise, default False
        SN_ratio (float, optional): SNR of the perlin noise, default 4
        perlinScale (int, optional): Perlin scale factor, default 30
        perlinOctaves (int, optional): Octaves of perlin, default 4
        perlinPersistence (float, optional): Perlin persistence, default 0.6
        perlinSeed1 (int, optional): Seed of perlin noise for field1, default 0
        perlinSeed2 (int, optional): Seed of perlin noise for field2, default 0

        figsize (tuple, optional): Figure size in inches, default (10,8)
        show (bool, optional): Show figure, default True

    Returns:
        diff_slice_orig, diff_slice, X
        diff_slice_orig (2D np.array): The difference between field1 and field2 before noise and/or blur
        diff_slice (2D np.array): The difference between field1 and field2 after noise and/or blur; what is plotted

    """


    diff = np.zeros(field1.shape)
    for i in range(len(coords1)):
        diff[i] = field1[i,:] - field2[i,:]

    # Reshape to 2D arrays
    field1_reshaped = convertFieldToImage(field1, znodes=header1.znodes, xnodes=header1.xnodes, ynodes=header1.ynodes)
    field2_reshaped = convertFieldToImage(field2, znodes=header2.znodes, xnodes=header2.xnodes, ynodes=header2.ynodes)

    # Pick z = 0 slice (first layer)
    field1_slice = field1_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)
    field2_slice = field2_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)

    if x_padwidth_pixels is None:
        x_padwidth_pixels = padwidth_pixels

    if y_padwidth_pixels is None:
        y_padwidth_pixels = padwidth_pixels

    # pad image so everything is visible when blur is applied
    pad_width = ((y_padwidth_pixels,y_padwidth_pixels), (x_padwidth_pixels,x_padwidth_pixels), (0,0))
    field1_slice = np.pad(field1_slice, pad_width=pad_width, mode='constant', constant_values=0)
    field2_slice = np.pad(field2_slice, pad_width=pad_width, mode='constant', constant_values=0)

    field1_slice_orig = field1_slice.copy()
    field2_slice_orig = field2_slice.copy()

    diff_slice_orig = field1_slice_orig - field2_slice_orig

    if addNoise:
        # noise1 = np.random.uniform(size=field1_slice.shape)
        # noise2 = np.random.uniform(size=field2_slice.shape)


        noise1 = generate_perlin_noise_3d(field1_slice.shape, scale=perlinScale, octaves=perlinOctaves, persistence=perlinPersistence, seed=perlinSeed1)
        noise1 = (field1.max() / SN_ratio) * noise1

        noise2 = generate_perlin_noise_3d(field2_slice.shape, scale=perlinScale, octaves=perlinOctaves, persistence=perlinPersistence, seed=perlinSeed2)
        noise2 = (field2.max() / SN_ratio) * noise2

        noise1[:,:,2] = np.zeros(noise1[:,:,2].shape)
        noise2[:,:,2] = np.zeros(noise2[:,:,2].shape)

        field1_slice = field1_slice + noise1
        field2_slice = field2_slice + noise2

    diff_slice = field1_slice - field2_slice


    # Plot X and Y components
    fig, axs = plt.subplots(2, 3, figsize=figsize)#, sharex=True, sharey=True)
    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=suptitle_fontsize)

    # X component original
    X = diff_slice_orig[:, :, 0]
    biggestValueX = max(abs(X.min()), abs(X.max()))
    Xnorm = Normalize()
    if biggestValueX != 0:
        Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
    im00 = axs[0][0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
    axs[0][0].set_title("ΔMx")
    axs[0][0].set_aspect('equal')
    plt.colorbar(im00, ax=axs[0][0])

    # X component
    X = diff_slice[:, :, 0]
    if blur:
        if half:
            X = convolve(X, gaussian_kernel(sigma))
        else:
            X = gaussian_filter(X, sigma=sigma)
    biggestValueX = max(abs(X.min()), abs(X.max()))
    Xnorm = Normalize()
    if biggestValueX != 0:
        Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
    im10 = axs[1][0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
    axs[1][0].set_title("ΔMx (with blur)")# and noise)")
    axs[1][0].set_aspect('equal')
    plt.colorbar(im10, ax=axs[1][0])

    # Y component original
    Y = diff_slice_orig[:, :, 1]
    biggestValueY = max(abs(Y.min()), abs(Y.max()))
    Ynorm = Normalize()
    if biggestValueY != 0:
        Ynorm = TwoSlopeNorm(0,-biggestValueY, biggestValueY)
    im01 = axs[0][1].imshow(Y, origin='lower', cmap='bwr', norm=Ynorm)
    axs[0][1].set_title("ΔMy")
    axs[0][1].set_aspect('equal')
    plt.colorbar(im01, ax=axs[0][1])

    # min_val = np.min(Y)
    # max_val = np.max(Y)
    # Ynormalized = (Y - min_val) / (max_val - min_val)
    # plt.imsave("Yorig.png", Ynormalized, cmap="gray")

    # Y component
    Y = diff_slice[:, :, 1]
    if blur:
        Y = gaussian_filter(Y, sigma=sigma)
        # Y = gaussian_filter_kernel_2d(sigma)
    biggestValueY = max(abs(Y.min()), abs(Y.max()))
    Ynorm = Normalize()
    if biggestValueY != 0:
        Ynorm = TwoSlopeNorm(0,-biggestValueY, biggestValueY)
    im11 = axs[1][1].imshow(Y, origin='lower', cmap='bwr', norm=Ynorm)
    axs[1][1].set_title("ΔMy (with blur)")# and noise)")
    axs[1][1].set_aspect('equal')
    plt.colorbar(im11, ax=axs[1][1])

    # min_val = np.min(Y)
    # max_val = np.max(Y)
    # Ynormalized = (Y - min_val) / (max_val - min_val)
    # plt.imsave("Y.png", Ynormalized, cmap="gray")

    # Z component original
    Z = diff_slice_orig[:, :, 2]
    biggestValueZ = max(abs(Z.min()), abs(Z.max()))
    Znorm = Normalize()
    if biggestValueZ != 0:
        Znorm = TwoSlopeNorm(0,-biggestValueZ, biggestValueZ)
    im02 = axs[0][2].imshow(Z, origin='lower', cmap='bwr', norm=Znorm)
    axs[0][2].set_title("ΔMz")
    axs[0][2].set_aspect('equal')
    plt.colorbar(im02, ax=axs[0][2])


    # Z component
    Z = diff_slice[:, :, 2]
    if blur:
        Z = gaussian_filter(Z, sigma=sigma)
    biggestValueZ = max(abs(Z.min()), abs(Z.max()))
    Znorm = Normalize()
    if biggestValueZ != 0:
        Znorm = TwoSlopeNorm(0, -biggestValueZ, biggestValueZ)
    im12 = axs[1][2].imshow(Z, origin='lower', cmap='bwr', norm=Znorm)
    axs[1][2].set_title("ΔMz (with blur)")# and/or noise)")
    axs[1][2].set_aspect('equal')
    plt.colorbar(im12, ax=axs[1][2])



    extent = [-header1.R0, header1.R0, -header1.R1, header1.R1]
    xrange = header1.R0/2 + (pad_width[0][0] * round(header1.xstepsize * 1e9))
    yrange = header1.R1/2 + (pad_width[1][0] * round(header1.ystepsize * 1e9))
    extent = [-xrange, xrange, -yrange, yrange]
    im00.set_extent(extent)
    im01.set_extent(extent)
    im02.set_extent(extent)
    im10.set_extent(extent)
    im11.set_extent(extent)
    im12.set_extent(extent)

    for ax in axs.flatten():
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
        # ax.set_aspect('equal', adjustable='box')

    plt.tight_layout(pad=1)
    count = 1
    while os.path.exists(os.path.join(savefolder, filename)):
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{count}{ext}"
        count += 1
    plt.savefig(os.path.join(savefolder, filename))
    if show:
        plt.show()

    plt.close("all")
    return diff_slice_orig, diff_slice, X
    

def plotField(field, coords, header:Header, zlayer=0, title=None, savefolder="/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square_3/", filename="default.png"):
    
    field_reshaped = convertFieldToImage(field, znodes=header.znodes, xnodes=header.xnodes, ynodes=header.ynodes)
    # Pick z = 0 slice (first layer)
    field_slice = field_reshaped[zlayer]  # shape: (ynodes, xnodes, 3)

    pad_width = ((50,50), (50,50), (0,0))
    field_slice = np.pad(field_slice, pad_width=pad_width, mode='constant', constant_values=0)

    # Plot X and Y components
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # X component
    # if field_slice[:, :, 0].min() == 0
    xmin = -field_slice[:, :, 0].max()
    xmax = field_slice[:, :, 0].max()
    Xnorm = Normalize()
    if xmin < 0 and xmax > 0:
        Xnorm = TwoSlopeNorm(0,xmin, xmax)
    Xnorm = TwoSlopeNorm(0,-8e5, 8e5)
    
    im0 = axs[0].imshow(field_slice[:, :, 0], origin='lower', cmap='bwr', norm=Xnorm)
    axs[0].set_title("Mx")
    axs[0].set_aspect('equal')
    plt.colorbar(im0, ax=axs[0])

    # Y component
    Ynorm = TwoSlopeNorm(0,-8e5, 8e5)
    im1 = axs[1].imshow(field_slice[:, :, 1], origin='lower', cmap='bwr', norm=Ynorm)
    axs[1].set_title("My")
    axs[1].set_aspect('equal')
    plt.colorbar(im1, ax=axs[1])

    # Z component
    Znorm = TwoSlopeNorm(0,-8e5, 8e5)
    im2 = axs[2].imshow(field_slice[:, :, 2], origin='lower', cmap='bwr', norm=Znorm)
    axs[2].set_title("Mz")
    axs[2].set_aspect('equal')
    plt.colorbar(im2, ax=axs[2])

    xrange = header.R0/2 + (pad_width[0][0] * round(header.xstepsize * 1e9))
    yrange = header.R1/2 + (pad_width[1][0] * round(header.ystepsize * 1e9))
    extent = [-xrange, xrange, -yrange, yrange]
    # extent = [-header.R0, header.R0, -header.R1, header.R1]
    im0.set_extent(extent)
    im1.set_extent(extent)
    im2.set_extent(extent)

    if title != None:
        fig.suptitle(title)
    plt.savefig(os.path.join(savefolder, filename))
    plt.tight_layout()
    # plt.show()
    plt.close()

if __name__ == "__main__":

    coords1mT, field1mT, _ = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/2umx1um_nanomagnet/data/1um_squircle-Oxs_TimeDriver-Magnetization-25-1175636.omf")
    coordsneg1mT, fieldneg1mT, _ = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-24.omf")


    field1mT[:,0] = field1mT[:,0] / (np.sqrt(np.power(field1mT[:,0], 2) + np.power(field1mT[:,1], 2) + np.power(field1mT[:,2], 2)))
    field1mT[:,1] = field1mT[:,1] / (np.sqrt(np.power(field1mT[:,0], 2) + np.power(field1mT[:,1], 2) + np.power(field1mT[:,2], 2)))
    field1mT[:,2] = field1mT[:,2] / (np.sqrt(np.power(field1mT[:,0], 2) + np.power(field1mT[:,1], 2) + np.power(field1mT[:,2], 2)))
    # coords1mT, field1mT = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square-Oxs_TimeDriver-Magnetization-00-0000000.omf")

    coords1mT = coords1mT[::2]
    field1mT = field1mT[::2]*8
    

    plt.quiver(coords1mT[:,0], coords1mT[:,1], field1mT[:,0], field1mT[:,1], color='b', scale=1, scale_units='dots')
    plt.gca().set_aspect('equal')
    plt.show()

    # coords, field = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square-Oxs_TimeDriver-Magnetization-00-0000000.omf")
    # print("Coordinates shape:", coords.shape)  # (N, 3)
    # print("Field shape:", field.shape)        # (N, 3)

    # coords = coords[:,:2]
    # field = field[:,:2]

    # plt.quiver(coords[:,0][::5], coords[:,1][::5], field[:,0][::5], field[:,1][::5], color='b', scale=10000000, scale_units='xy')
    # # plt.streamplot(coords[:,0], coords[:,1], field[:,0], field[:,1], density=1.4, linewidth=None, color='#A23BEC')
    # plt.gca().set_aspect('equal')
    # plt.show()
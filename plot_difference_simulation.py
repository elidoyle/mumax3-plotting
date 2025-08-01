from ovf_reader import *
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from PIL import Image
import cv2
from playsound3 import playsound


# folder = "/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_squircle/diffpics"
folder = "/Users/eli/CWRU/Berezovsky Lab/oommf_files/1umx0.75um_nanomagnet_perpendicular/diffpics"

def make_dir_if_needed(path):
    if not os.path.exists(path):
        os.mkdir(path)
        print(f"created {path}")

def create_gif(images_folder, filename="out.gif"):
    # replace video extension with ".gif"
    gif_save_path = os.path.join(os.path.dirname(images_folder), filename)

    print(f"Saving GIF to: {gif_save_path} \n")

    # files = sorted(os.scandir(images_folder), key=lambda x: int(x.name.split(" ")[0]), reverse=False)
    files = list(os.scandir(images_folder))
    files.sort(key=lambda x: os.path.getmtime(x.path))
    # files = files[1:]
    # files = sorted(os.scandir(images_folder), key=lambda x: int(x.name.split(".")[0]), reverse=False)
    # accumulate PIL image objects
    pil_images = []
    for file in files:
        img = Image.open(file.path)
        img_array = np.array(img)
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        pil_images.append(Image.fromarray(img_array))
        
        # pil_images.append(Image.fromarray(img))

    # create GIF
    pil_images[0].save(gif_save_path, 
                        format="GIF", 
                        append_images=pil_images, 
                        save_all=True, 
                        duration=50, # duration that each frame is displayed
                        loop=0)

# create_gif("/Users/eli/wiggle/7.50e-07_x_2.50e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle/7.50e-07_x_2.50e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle.out/fieldpics", filename="fields.gif")
# create_gif("/Users/eli/wiggle/7.50e-07_x_2.50e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle/7.50e-07_x_2.50e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle.out/diffpics", filename="diffs.gif")
# sys.exit(0)

# # # for d in os.scandir('/Users/eli/CWRU/Berezovsky Lab/mumax3/autoscripts'):
# for d in os.scandir('/Users/eli/wiggle'):
#     if d.is_dir():

#         create_gif(f'/Users/eli/wiggle/{d.name}/{d.name}.out/diffpics', filename="diffs.gif")
#         create_gif(f'/Users/eli/wiggle/{d.name}/{d.name}.out/fieldpics', filename="fields.gif")

# #         # create_gif(f'/Users/eli/CWRU/Berezovsky Lab/mumax3/autoscripts/{d.name}/{d.name}.out/diffpics', filename="diffs.gif")
# #         # create_gif(f'/Users/eli/CWRU/Berezovsky Lab/mumax3/autoscripts/{d.name}/{d.name}.out/fieldpics', filename="fields.gif")
# playsound('/Users/eli/CWRU/Berezovsky Lab/alert-sound.mp3')
# sys.exit(0)

max_B = 75

def plotFields(folder="/Users/eli/CWRU/Berezovsky Lab/oommf_files/1umx1um_nanomagnet_starting_x/data"):
    savefolder = os.path.join(os.path.dirname(folder), "fieldpics")
    make_dir_if_needed(savefolder)
    
    # folder = "/Users/eli/CWRU/Berezovsky Lab/oommf_files/1umx1um_nanomagnet/data"
    # individual fields
    # files_with_ds_store = sorted(os.scandir(folder), key=lambda x: int(x.name.split(" ")[0]))
    files = sorted([file for file in os.scandir(folder) if file.name.endswith(".ovf")], key=lambda x: int(x.name.split(" ")[0]))
    if len(files) < 2:
        coords, data, header = load_npz_with_coords(os.path.join(folder, "real_done.npz"))
        print("running")
        for i in range(0, data.shape[0]):
            plotField(
                data[i,:,:],
                coords,
                header,
                zlayer=0,
                title=f"{max_B-i} mT",
                savefolder=savefolder, 
                filename=f"{max_B-i}.png"
            )
        plt.close("all")

    # else:
    #     for i in range(0,len(files)):
    #         coords, field, header = load_ovf_text_with_coords(files[i].path)
    #         plotField(
    #             field,
    #             coords,
    #             header,
    #             zlayer=0,
    #             title=f"{max_B-i} mT",
    #             savefolder=savefolder, 
    #             filename=f"{max_B-i}.png"
    #         )
    #     plt.close("all")

    else:
        for i in range(0,len(files)):
            coords, field, header = load_ovf_text_with_coords(files[i].path)
            filename, _ = os.path.splitext(files[i].name)
            
            plotField(
                field,
                coords,
                header,
                zlayer=0,
                title=filename,
                savefolder=savefolder, 
                filename=f"{filename}.png"
            )
        plt.close("all")


# plotFields("/Users/eli/Downloads/2.00e-06_x_3.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_bias.out/data")
# playsound('/Users/eli/CWRU/Berezovsky Lab/alert-sound.mp3')
# sys.exit(0)

def plotDiffs(folder="/Users/eli/CWRU/Berezovsky Lab/oommf_files/1umx1um_nanomagnet_starting_x/data"):
    # differences in a sequence
    savefolder = os.path.join(os.path.dirname(folder), "diffpics")
    make_dir_if_needed(savefolder)

    # files_with_ds_store = sorted(os.scandir(folder), key=lambda x: x.name)
    # files = [file for file in files_with_ds_store if file.name != ".DS_Store"]
    files = sorted([file for file in os.scandir(folder) if file.name.endswith(".ovf")], key=lambda x: int(x.name.split(" ")[0]))
    if len(files) < 2:
        coords, data, header = load_npz_with_coords(os.path.join(folder, "real_done.npz"))
        for i in range(0,data.shape[0]-1):

            

            diff_slice_orig, diffslice, _ = plotDifference3(
                data[i, :, :], 
                data[i+1, :, :], 
                coords, 
                coords,
                header,
                header,
                zlayer=0,
                suptitle=f"M(H={max_B-i}mT) - M(H={max_B-i-1}mT)",
                savefolder=savefolder,
                filename=f"{max_B-i}-{max_B-i-1}.png",
                blur=True,
                sigma=15,
                addNoise=False,
                SN_ratio=4,
                perlinScale=10, 
                perlinOctaves=1, 
                perlinPersistence=0.5,
                perlinSeed1=1,
                perlinSeed2=2
            )
        plt.close("all")

    # else:
    #     for i in range(0,len(files)-1):
    #         coords1, field1, header1 = load_ovf_text_with_coords(files[i].path)
    #         coords2, field2, header2 = load_ovf_text_with_coords(files[i+1].path)

    #         diff_slice_orig, diffslice, _ = plotDifference3(
    #             field1, 
    #             field2, 
    #             coords1, 
    #             coords2,
    #             header1,
    #             header2,
    #             zlayer=0,
    #             suptitle=f"M(H={max_B-i}mT) - M(H={max_B-i-1}mT)",
    #             savefolder=savefolder,
    #             filename=f"{max_B-i}-{max_B-i-1}.png",
    #             blur=True,
    #             sigma=15,
    #             addNoise=False,
    #             SN_ratio=4,
    #             perlinScale=10, 
    #             perlinOctaves=1, 
    #             perlinPersistence=0.5,
    #             perlinSeed1=1,
    #             perlinSeed2=2
    #         )
    #     plt.close("all")

    else:
        for i in range(0,len(files)-1):
            coords1, field1, header1 = load_ovf_text_with_coords(files[i].path)
            coords2, field2, header2 = load_ovf_text_with_coords(files[i+1].path)

            filename1, _ = os.path.splitext(files[i].name)
            filename2, _ = os.path.splitext(files[i+1].name)

            diff_slice_orig, diffslice, _ = plotDifference3(
                field1, 
                field2, 
                coords1, 
                coords2,
                header1,
                header2,
                zlayer=0,
                suptitle=f"{filename1} - {filename2}",
                savefolder=savefolder,
                filename=f"{filename1} - {filename2}.png",
                blur=True,
                sigma=15,
                addNoise=False,
                SN_ratio=4,
                perlinScale=10, 
                perlinOctaves=1, 
                perlinPersistence=0.5,
                perlinSeed1=1,
                perlinSeed2=2
            )
        plt.close("all")

# coords, field, header = load_ovf_text_with_coords("/Users/eli/Downloads/1umx0.75um_nanomagnet_perpendicular_field-Oxs_GPU_TimeDriver-Magnetization-00-0000000-2.omf")
# plotField(
#             field,
#             coords,
#             header,
#             zlayer=0,
#             title=f"{0} mT",
#             savefolder="/Users/eli/Downloads", 
#             filename=f"{0}.png"
#         )
# sys.exit(0)

# plotDiffs("/Users/eli/Downloads/2.00e-06_x_3.00e-07_nanomagnet_cellsizes_5.00e-09_5.00e-09_2.00e-08_bias.out/data")
# plotDiffs("/Users/eli/Downloads/2.00e-06_x_3.00e-07_nanomagnet_cellsizes_5.00e-09_5.00e-09_2.00e-08_wiggle.out/data")
#
# playsound('/Users/eli/CWRU/Berezovsky Lab/alert-sound.mp3')
# sys.exit(0)

# for d in os.scandir('/Users/eli/autoscripts'):
#     if d.is_dir():
        
#         plotFields(f'/Users/eli/autoscripts/{d.name}/{d.name}.out/data')
#         plotDiffs(f'/Users/eli/autoscripts/{d.name}/{d.name}.out/data')

# playsound('/Users/eli/CWRU/Berezovsky Lab/alert-sound.mp3')
# sys.exit(0)
def several_mumax():
    for d in os.scandir('/Users/eli/wiggle'):
        if d.is_dir():
            
            plotFields(f'/Users/eli/wiggle/{d.name}/{d.name}.out/data')
            plotDiffs(f'/Users/eli/wiggle/{d.name}/{d.name}.out/data')
            create_gif(f"/Users/eli/wiggle/{d.name}/{d.name}.out/fieldpics", filename="fields.gif")
            create_gif(f"/Users/eli/wiggle/{d.name}/{d.name}.out/diffpics", filename="diffs.gif")

    # base = "/Users/eli/Desktop/5.00e-07_x_4.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08/5.00e-07_x_4.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08.out"
    # plotFields(folder=f"{base}/data")
    # plotDiffs(folder=f"{base}/data")
    # create_gif(f"{base}/fieldpics", filename="fields.gif")
    # create_gif(f"{base}/diffpics", filename="diffs.gif")
    playsound('/Users/eli/CWRU/Berezovsky Lab/alert-sound.mp3')
    # sys.exit(0)

# file1 = '/Users/eli/2.00e-06_x_2.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle/2.00e-06_x_2.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle.out/data/15 5 mT.ovf'
# file2 = '/Users/eli/2.00e-06_x_2.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle/2.00e-06_x_2.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_wiggle.out/data/25 -5 mT.ovf'

# coords1, field1, header1 = load_ovf_text_with_coords(file1)
# coords2, field2, header2 = load_ovf_text_with_coords(file2)
# filename1, _ = os.path.splitext(os.path.basename(file1))
# filename2, _ = os.path.splitext(os.path.basename(file2))

# plotDifference3(
#                 field1, 
#                 field2, 
#                 coords1, 
#                 coords2,
#                 header1,
#                 header2,
#                 zlayer=0,
#                 suptitle=f"{filename1} - {filename2}",
#                 savefolder=os.path.dirname(os.path.dirname(file1)),
#                 filename=f"{filename1} - {filename2}.png",
#                 blur=True,
#                 sigma=15,
#                 addNoise=False,
#                 SN_ratio=4,
#                 perlinScale=10, 
#                 perlinOctaves=1, 
#                 perlinPersistence=0.5,
#                 perlinSeed1=1,
#                 perlinSeed2=2
#             )

# sys.exit(0)





# for obj in os.scandir("/Users/eli/CWRU/Berezovsky Lab/mumax3/autoscripts/"):
#     if obj.is_dir() and "nanomagnet" in obj.name:
#         subdir = os.path.join(obj.path, obj.name + ".out", "data")
#         plotFields(folder=subdir)
#         plotDiffs(folder=subdir)

"""
generate all
"""
# # root = "/Users/eli/Downloads/2.00e-06_x_3.00e-07_nanomagnet_cellsizes_1.00e-09_1.00e-09_2.00e-08_bias.out"
# root = "/Users/eli/Downloads/2um_squircle_strong_x_some_z_wiggle_y"
#
# plotFields(folder=os.path.join(root, "data"))
# plotDiffs(folder=os.path.join(root, "data"))
# create_gif(os.path.join(root, "diffpics"), filename="diffs.gif")
# create_gif(os.path.join(root, "fieldpics"), filename="fields.gif")

# sys.exit(0)


#     plotDifference(
#         field1, 
#         field2, 
#         coords1, 
#         coords2,
#         savefolder=os.path.dirname(folder),
#         filename=f"{11-i}-{11-i-1}.png"
#     )

def plot_diff_of_2_fields():
    # coords1, field1 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-09.omf")
    # coords2, field2 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-11.omf")

    # coords1, field1 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-15.omf")
    # coords2, field2 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-17.omf")

    # coords1, field1 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-07.omf")
    # coords2, field2 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-13.omf")

    # coords1, field1 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_alternating/rotated_1um_square_alternating-Oxs_TimeDriver-Magnetization-neg6mT.omf")
    # coords2, field2 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_alternating/rotated_1um_square_alternating-Oxs_TimeDriver-Magnetization-neg10mT.omf")

    # coords1, field1 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_past_zero_back_to_zero-Oxs_TimeDriver-Magnetization-1mT.omf")
    # coords2, field2 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_past_zero_back_to_zero-Oxs_TimeDriver-Magnetization-neg1mT.omf")


    # coords1, field1 = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-02.omf")
    # coords2, field2 = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square_4/data/rotated_1um_square_4-Oxs_TimeDriver-Magnetization-08.omf")

    # coords1, field1, header1 = load_ovf_text_with_coords('/Users/eli/CWRU/Berezovsky Lab/oommf_files/1um_squircle/data/1um_squircle-Oxs_TimeDriver-Magnetization-20-0066816.omf')
    # coords2, field2, header2 = load_ovf_text_with_coords('/Users/eli/CWRU/Berezovsky Lab/oommf_files/1um_squircle/data/1um_squircle-Oxs_TimeDriver-Magnetization-30-0314474.omf')

    # coords1, field1, header1 = load_ovf_text_with_coords('/Users/eli/CWRU/Berezovsky Lab/oommf_files/1um_squircle/data/1um_squircle-Oxs_TimeDriver-Magnetization-22-0149199.omf')
    # coords2, field2, header2 = load_ovf_text_with_coords('/Users/eli/CWRU/Berezovsky Lab/oommf_files/1um_squircle/data/1um_squircle-Oxs_TimeDriver-Magnetization-28-0273458.omf')

    # coords1, field1, header1 = load_ovf_text_with_coords('/Users/eli/Downloads/2.00e-06_x_3.00e-07_nanomagnet_cellsizes_5.00e-09_5.00e-09_2.00e-08_bias.out/data/11 45 mT.ovf')
    # coords2, field2, header2 = load_ovf_text_with_coords('/Users/eli/Downloads/2.00e-06_x_3.00e-07_nanomagnet_cellsizes_5.00e-09_5.00e-09_2.00e-08_bias.out/data/9 35 mT.ovf')
    coords1, field1, header1 = load_ovf_text_with_coords('/Users/eli/Downloads/2um_squircle_strong_x_some_z_wiggle_y.out/data/15 5 mT.ovf')
    coords2, field2, header2 = load_ovf_text_with_coords('/Users/eli/Downloads/2um_squircle_strong_x_some_z_wiggle_y.out/data/25 -5 mT.ovf')

    # coords1, field1, header1 = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/2umx1um_nanomagnet/data/1um_squircle-Oxs_TimeDriver-Magnetization-10-0621861.omf")
    # coords2, field2, header2 = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/2umx1um_nanomagnet/data/1um_squircle-Oxs_TimeDriver-Magnetization-20-0962690.omf")


    # coords1, field1 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_past_zero_back_to_zero-Oxs_TimeDriver-Magnetization-0mT.omf")
    # coords2, field2 = load_ovf_text_with_coords("oommf_files/rotated_1um_square_past_zero_back_to_zero-Oxs_TimeDriver-Magnetization-neg1mT.omf")
    # field2 = np.zeros(field2.shape)

    diff_slice_orig, diffslice, X = plotDifference3(
            field1,
            field2,
            coords1,
            coords2,
            header1,
            header2,
            savefolder="/Users/eli/Downloads/out",#os.path.dirname("/Users/eli/out"),#/CWRU/Berezovsky Lab/oommf_files/"),
            # savefolder=os.path.dirname(folder),
            # filename=f"2.00e-06_x_3.00e-07_nanomagnet_cellsizes_5.00e-09_5.00e-09_2.00e-08_bias_45mT_35mT_sigma_150.png",
            filename="2um_squircle_strong_x_some_z_wiggle_y_5mT_-5mT_sigma_150.png",
            zlayer=0,
            suptitle=None,
            padwidth_pixels=200,
            blur=True,
            sigma=150,
            half=False,
            addNoise=False,
            SN_ratio=4,
            perlinScale=30,
            perlinOctaves=4,
            perlinPersistence=0.5,
            perlinSeed1=1,
            perlinSeed2=2,
            show=True
        )

    # diff_slice_orig2, diffslice2, X2 = plotDifference3(
    #         field1,
    #         field2,
    #         coords1,
    #         coords2,
    #         atlas_R0_nm=750,
    #         savefolder=os.path.dirname(folder),
    #         filename=f"{1}-{-1}_vortices.png",
    #         blur=True,
    #         sigma=15,
    #         half=True,
    #         addNoise=False,
    #         SN_ratio=4,
    #         perlinScale=30,
    #         perlinOctaves=4,
    #         perlinPersistence=0.5,
    #         perlinSeed1=1,
    #         perlinSeed2=2,
    #         show=False
    #     )

    # fig, axs = plt.subplots(1,2)

    # biggestValueX = max(abs(X.min()), abs(X.max()))
    # Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
    # axs[0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)

    # biggestValueX2 = max(abs(X2.min()), abs(X2.max()))
    # X2norm = TwoSlopeNorm(0,-biggestValueX2, biggestValueX2)
    # axs[1].imshow(X2, origin='lower', cmap='bwr', norm=X2norm)
    plt.show()


# field2 = np.zeros_like(field2)
# d = {}
# for s in np.arange(0,26,5):
#     diff_slice_orig, diffslice = plotDifference3(
#         field1,
#         field2,
#         coords1,
#         coords2,
#         atlas_R0_nm=750,
#         savefolder=os.path.dirname(folder),
#         filename=f"{1}-{-1}sigma{s}.png",
#         blur=True,
#         sigma=s,
#         addNoise=False,
#         SN_ratio=4,
#         perlinScale=10,
#         perlinOctaves=1,
#         perlinPersistence=0.5,
#         perlinSeed1=1,
#         perlinSeed2=2
#     )
#     d[s] = diffslice
#
# plt.close("all")
# # Plot X and Y components
# fig, axs = plt.subplots(2, 3, figsize=(18, 8))
#
# blur=True
# atlas_R0_nm=750
#
# # X component
# s = list(d.keys())[0]
# X = d[s][:, :, 0]
# if blur:
#     X = gaussian_filter(X, sigma=s)
# biggestValueX = max(abs(X.min()), abs(X.max()))
# Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
# im00 = axs[0][0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
# axs[0][0].set_title(f"ΔMx (sigma={s})")
# axs[0][0].set_aspect('equal')
# plt.colorbar(im00, ax=axs[0][0])
#
# # X component
# s = list(d.keys())[1]
# X = d[s][:, :, 0]
# if blur:
#     X = gaussian_filter(X, sigma=s)
# biggestValueX = max(abs(X.min()), abs(X.max()))
# Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
# im01 = axs[0][1].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
# axs[0][1].set_title(f"ΔMx (sigma={s})")
# axs[0][1].set_aspect('equal')
# plt.colorbar(im01, ax=axs[0][1])
#
# s = list(d.keys())[2]
# X = d[s][:, :, 0]
# if blur:
#     X = gaussian_filter(X, sigma=s)
# biggestValueX = max(abs(X.min()), abs(X.max()))
# Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
# im02 = axs[0][2].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
# axs[0][2].set_title(f"ΔMx (sigma={s})")
# axs[0][2].set_aspect('equal')
# plt.colorbar(im02, ax=axs[0][2])
#
# s = list(d.keys())[3]
# X = d[s][:, :, 0]
# if blur:
#     X = gaussian_filter(X, sigma=s)
# biggestValueX = max(abs(X.min()), abs(X.max()))
# Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
# im10 = axs[1][0].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
# axs[1][0].set_title(f"ΔMx (sigma={s})")
# axs[1][0].set_aspect('equal')
# plt.colorbar(im10, ax=axs[1][0])
#
# s = list(d.keys())[4]
# X = d[s][:, :, 0]
# if blur:
#     X = gaussian_filter(X, sigma=s)
# biggestValueX = max(abs(X.min()), abs(X.max()))
# Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
# im11 = axs[1][1].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
# axs[1][1].set_title(f"ΔMx (sigma={s})")
# axs[1][1].set_aspect('equal')
# plt.colorbar(im11, ax=axs[1][1])
#
# s = list(d.keys())[5]
# X = d[s][:, :, 0]
# if blur:
#     X = gaussian_filter(X, sigma=s)
# biggestValueX = max(abs(X.min()), abs(X.max()))
# Xnorm = TwoSlopeNorm(0,-biggestValueX, biggestValueX)
# im12 = axs[1][2].imshow(X, origin='lower', cmap='bwr', norm=Xnorm)
# axs[1][2].set_title(f"ΔMx (sigma={s})")
# axs[1][2].set_aspect('equal')
# plt.colorbar(im12, ax=axs[1][2])
#
# extent = [-atlas_R0_nm, atlas_R0_nm, -atlas_R0_nm, atlas_R0_nm]
# im00.set_extent(extent)
# im01.set_extent(extent)
# im02.set_extent(extent)
# im10.set_extent(extent)
# im11.set_extent(extent)
# im12.set_extent(extent)
#
# for ax in axs.flatten():
#     ax.set_xlabel("x (nm)")
#     ax.set_ylabel("y (nm)")
#
# plt.tight_layout(pad=1)
# # plt.savefig(os.path.join(savefolder, filename))
# plt.show()
# # coords1mT, field1mT = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square-Oxs_TimeDriver-Magnetization-02-0035802.omf")
# # coordsneg1mT, fieldneg1mT = load_ovf_text_with_coords("/Users/eli/CWRU/Berezovsky Lab/oommf_files/rotated_1um_square-Oxs_TimeDriver-Magnetization-03-0064074.omf")
#
#
#
# # plt.quiver(coords1mT[:,0], coords1mT[:,1], diff[:,0], diff[:,1], color='b')
# # plt.show()



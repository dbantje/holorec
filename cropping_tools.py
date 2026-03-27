__all__ = ['_crop_to_square', '_manual_crop']

def _crop_to_square(image):
    """
    Return a square, centered crop of ``image``.
    """
    sh = image.shape
    if sh[0] == sh[1]:
        square_image = image
    else:
        L = min(sh)//2
        square_image = image[sh[0]//2-L:sh[0]//2+L,
                             sh[1]//2-L:sh[1]//2+L]

    return square_image


def _manual_crop(image):
    """
    Manually crop ``image`` according to user input.
    """
    import matplotlib.pyplot as plt

    unhappy_with_crop = True
    print('Image dimensions are {} x {}'.format(image.shape[0],
                                                image.shape[1]))
    while unhappy_with_crop:
        non_square = True
        while non_square:
            x_start = int(input('Enter first slicing index: '))
            x_end = int(input('Enter second slicing index: '))
            y_start = int(input('Enter third slicing index: '))
            y_end = int(input('Enter fourth slicing index: '))
            N = x_end - x_start
            M = y_end - y_start
            print('Crop dimensions are {} x {}.'.format(N,M))
            if N != M:
                print('Crop is not square, reenter slicing indices!')
            else:
                non_square = False
        plt.figure()
        plt.title('Cropped image')
        crop = image[x_start:x_end, y_start:y_end]
        plt.imshow(crop, cmap='gray')
        plt.show()
        answer = input('Happy with crop (y/n)? ')
        if answer is 'y':
            return crop


def _bg_crop(image, background, plot=False):
    """
    Crop based on background image. The FOV is found automatically.
    """
    import numpy as np

    sub = image - background
    N,M = sub.shape
    diff = M-N
    new_size = min(M,N)
    profile = np.zeros(np.abs(diff))
    if diff < 0:
        sub = sub.T
        image = image.T
        background = background.T
    for i in range(np.abs(diff)):
        profile[i] = np.sum(sub[:,i:i+new_size])
    m = np.argmax(profile)
    crop = image[:,m:m+new_size]
    bg_crop = background[:,m:m+new_size]

    if diff < 0:
        crop = crop.T
        bg_crop = bg_crop.T

    if plot:
        import matplotlib.pyplot as plt

        norm = plt.Normalize(vmin=image.min(), vmax=image.max())
        mask = np.ones_like(image)
        mask[:,m:m+new_size] = 0
        rest = np.ma.array(image, mask=np.abs(mask-1))
        centre = np.ma.array(image, mask=mask)
        if diff < 0:
            rest = rest.T
            centre = centre.T
        two_part_image = (plt.cm.gray(norm(rest))
                          +plt.cm.viridis(norm(centre)))

        plt.imshow(two_part_image)
        plt.show()

    return crop, bg_crop

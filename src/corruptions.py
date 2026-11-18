import math
import torchvision.transforms.functional as TF

# Three severities each. Inputs are (3, H, W) float tensors in [0, 1]
SEVERITIES = {
    "haze":     [0.2, 0.4, 0.6],  
    "blur":     [0.5, 1.0, 2.0],    
    "darken":   [0.8, 0.6, 0.4],    
    "brighten": [1.25, 1.5, 2.0],
}


def haze(x, a, airlight=0.8):
    return (1 - a) * x + a * airlight


def blur(x, sigma):
    k = 2 * math.ceil(3 * sigma) + 1       
    return TF.gaussian_blur(x, kernel_size=k, sigma=sigma)


def scale_brightness(x, f):
    return (x * f).clamp(0, 1)


def get_corruption(name, level):
    """level is 1, 2 or 3. Returns a function x -> corrupted x."""
    v = SEVERITIES[name][level - 1]
    if name == "haze":
        return lambda x: haze(x, v)
    if name == "blur":
        return lambda x: blur(x, v)
    return lambda x: scale_brightness(x, v)
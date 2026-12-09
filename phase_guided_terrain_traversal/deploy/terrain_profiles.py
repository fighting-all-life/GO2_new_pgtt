"""Additional native MuJoCo evaluation courses in the same forward corridor."""
import math
from xml.etree.ElementTree import SubElement


def add_course(world, profile, height, edge, tread):
    def platform(name, left, right, top):
        if top > 0:
            SubElement(world, 'geom', name=name, type='box',
                       pos=f'{(left+right)/2} 0 {top/2}',
                       size=f'{(right-left)/2} 3 {top/2}', contype='2', conaffinity='1')

    if profile == 'steps':
        for i in range(6):
            left = edge + tread*i
            width = tread if i < 5 else 12.
            if height:
                half_z = (i+1)*height/2
                SubElement(world, 'geom', name=f'step_{i+1}', type='box',
                           pos=f'{left+width/2} 0 {half_z}', size=f'{width/2} 3 {half_z}',
                           contype='2', conaffinity='1')
        return 0.
    if profile == 'downsteps':
        platform('upper_deck', -6, edge, 6*height)
        for i in range(5):
            platform(f'step_{i+1}', edge+i*tread, edge+(i+1)*tread, (5-i)*height)
        return 6*height
    if profile not in ('uphill', 'downhill'):
        raise ValueError(profile)
    length = 5*tread
    # Use the same peak height as the six-step course.
    peak = 6*height
    z0, z1 = (0,peak) if profile=='uphill' else (peak,0)
    platform('start_deck', -6, edge, z0)
    platform('end_deck', edge+length, edge+length+12, z1)
    angle = math.atan2(z1-z0, length)
    thickness = .03
    SubElement(world, 'geom', name='ramp', type='box',
               pos=f'{edge+length/2+thickness*math.sin(angle)} 0 {(z0+z1)/2-thickness*math.cos(angle)}',
               quat=f'{math.cos(angle/2)} 0 {-math.sin(angle/2)} 0',
               size=f'{math.hypot(length,z1-z0)/2} 3 {thickness}', contype='2', conaffinity='1')
    return z0

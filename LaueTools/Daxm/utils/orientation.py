#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Crystal orientation descriptors and their conversions (Orientation): rotation matrix, Bunge Euler angles
(phi1, Phi, phi2), axis-angle pair (r, theta), Rodrigues vector, unit quaternion (q0, q1, q2, q3).
Angles in radians unless the name says deg.

Known defects of the conversions (code unchanged): rtheta_to_rod calls r(i) instead of r[i]; mat[2, 1] of
quat_to_mat has the sign of q0*q1 reversed; mat_to_euler uses the degenerate formula when Phi is not 0 or pi."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import os, sys

import numpy as np


CONVERSION_EPS = 1e-8


class OrientationError(Exception):
    """raised for a matrix that is not 3x3"""
    pass


class Orientation(object):

    # Constructors
    """Orientation of a crystal stored as a 3x3 rotation matrix (numpy.matrix, float32).

    mat: ndarray (3, 3), default identity. Other constructors: Orientation.euler_deg, euler, rtheta, rod, quat."""
    def __init__(self, mat=None):

        if mat is None:
            mat = np.identity(3, dtype=np.float32)

        if mat.shape != (3, 3):
            raise OrientationError("3x3 matrix expected for initialization!")

        self.mat = np.matrix(mat, dtype=np.float32)

    @classmethod
    def mat(cls, mat):
        # from rotation matrix
        """Orientation from a rotation matrix (3, 3) (class method; on an instance, mat is the matrix)"""
        return cls(mat)

    @classmethod
    def euler_deg(cls, euler):
        # from euler angles in degrees according to bunge convention
        """Orientation from Bunge Euler angles (phi1, Phi, phi2) in degrees"""
        return cls.euler(np.radians(euler))

    @classmethod
    def euler(cls, euler_rad):
        # from euler angles in radians
        """Orientation from Bunge Euler angles (phi1, Phi, phi2) in radians"""
        return cls(cls.euler_to_mat(euler_rad))

    @classmethod
    def rtheta(cls, rtheta):
        # from rotation axis/angle pair
        """Orientation from an axis-angle pair [r, theta]: r unit vector (3,), theta radians"""
        return cls(cls.rtheta_to_mat(rtheta))

    @classmethod
    def rod(cls, rod):
        # from rodrigues vector
        """Orientation from a Rodrigues vector (3,): r * tan(theta / 2)"""
        return cls(cls.rod_to_mat(rod))

    @classmethod
    def quat(cls, quat):
        # from quaternion
        """Orientation from a unit quaternion [q0, q1, q2, q3] (q0 scalar part)"""
        return cls(cls.quat_to_mat(quat))

    # Descriptor conversion methods
    @staticmethod
    def euler_to_mat(euler):

        """rotation matrix (numpy.matrix (3, 3)) of Bunge Euler angles (phi1, Phi, phi2) in radians"""
        phi1, phi, phi2 = euler

        mat = np.identity(3, dtype=np.float32)

        cosphi1, sinphi1 = np.cos(phi1), np.sin(phi1)
        cosphi, sinphi = np.cos(phi), np.sin(phi)
        cosphi2, sinphi2 = np.cos(phi2), np.sin(phi2)

        mat[0, 0] = cosphi1*cosphi2 - sinphi1*sinphi2*cosphi
        mat[0, 1] = sinphi1*cosphi2 + cosphi1*sinphi2*cosphi
        mat[0, 2] = sinphi2*sinphi
        mat[1, 0] = -cosphi1*sinphi2 - sinphi1*cosphi2*cosphi
        mat[1, 1] = -sinphi1*sinphi2 + cosphi1*cosphi2*cosphi
        mat[1, 2] = cosphi2*sinphi
        mat[2, 0] = sinphi1*sinphi
        mat[2, 1] = -cosphi1*sinphi
        mat[2, 2] = cosphi

        return np.matrix(mat)

    @staticmethod
    def mat_to_euler(mat):

        """Bunge Euler angles [phi1, Phi, phi2] (radians) of a rotation matrix (3, 3)"""
        phi = np.arccos(mat[2, 2])

        if phi < CONVERSION_EPS or np.abs(phi - np.pi) < CONVERSION_EPS:

            phi1 = np.arctan2(mat[2, 0], -mat[2, 1])
            phi2 = np.arctan2(mat[0, 2],  mat[1, 2])

        else:  # by convention
            phi1 = np.arctan2(mat[0, 1], mat[0, 0])
            phi2 = 0

        return [phi1, phi, phi2]

    @staticmethod
    def rtheta_to_mat(rtheta):

        """rotation matrix (numpy.matrix (3, 3)) of [r, theta]: r unit vector (3,), theta radians"""
        mat = np.identity(3, dtype=np.float32)

        r, theta = rtheta
        costheta = np.cos(theta)
        sintheta = np.sin(theta)

        mat[0, 0] = r[0]*r[0]*(1 - costheta) + costheta
        mat[0, 1] = r[0]*r[1]*(1 - costheta) + r[2]*sintheta
        mat[0, 2] = r[0]*r[2]*(1 - costheta) - r[1]*sintheta
        mat[1, 0] = r[1]*r[0]*(1 - costheta) - r[2]*sintheta
        mat[1, 1] = r[1]*r[1]*(1 - costheta) + costheta
        mat[1, 2] = r[1]*r[2]*(1 - costheta) + r[0]*sintheta
        mat[2, 0] = r[2]*r[0]*(1 - costheta) + r[1]*sintheta
        mat[2, 1] = r[2]*r[1]*(1 - costheta) - r[0]*sintheta
        mat[2, 2] = r[2]*r[2]*(1 - costheta) + costheta

        return np.matrix(mat)

    @staticmethod
    def mat_to_rtheta(mat):

        """axis-angle pair [r (list of 3 floats), theta (radians, 0 to pi)] of a rotation matrix (3, 3)"""
        theta = np.arccos(0.5*(mat[0, 0] + mat[1, 1] + mat[2, 2] - 1))

        if theta < CONVERSION_EPS:
            theta = 0.
            r = [1, 0, 0]

        elif np.abs(np.pi - theta) < CONVERSION_EPS:
            theta = np.pi
            r = [np.sqrt(0.5*(mat[i, i] + 1)) for i in range(3)]

            m = np.argmax(r)

            sr = [np.sign(mat[i, m]) for i in range(3)]
            sr[m] = 1

            r = [r[i]*sr[i] for i in range(3)]

        else:
            r = [(mat[1, 2] - mat[2, 1])/(2.*np.sin(theta)),
                 (mat[2, 0] - mat[0, 2])/(2.*np.sin(theta)),
                 (mat[0, 1] - mat[1, 0])/(2.*np.sin(theta))]

        return [r, theta]

    @staticmethod
    def rtheta_to_quat(rtheta):

        """unit quaternion [q0, q1, q2, q3] of [r, theta]"""
        r, theta = rtheta

        return [np.cos(0.5 * theta),
                np.sin(0.5 * theta) * r[0],
                np.sin(0.5 * theta) * r[1],
                np.sin(0.5 * theta) * r[2]]

    @staticmethod
    def quat_to_rtheta(quat):

        """axis-angle pair [r, theta] of a unit quaternion [q0, q1, q2, q3]"""
        theta = 2.*np.arccos(quat[0])

        if theta > CONVERSION_EPS:
            r = [quat[i+1] / np.sin(0.5*theta) for i in range(3)]

        else:
            r = [1., 0., 0.]

        return [r, theta]

    @staticmethod
    def quat_to_mat(quat):

        """rotation matrix (numpy.matrix (3, 3)) of a unit quaternion [q0, q1, q2, q3]"""
        mat = np.identity(3, dtype=np.float32)

        mat[0, 0] = quat[0]**2 + quat[1]**2 - quat[2]**2 - quat[3]**2
        mat[0, 1] = 2.*(quat[1]*quat[2] + quat[0]*quat[3])
        mat[0, 2] = 2.*(quat[1]*quat[3] - quat[0]*quat[2])
        mat[1, 0] = 2.*(quat[1]*quat[2] - quat[0]*quat[3])
        mat[1, 1] = quat[0]**2 - quat[1]**2 + quat[2]**2 - quat[3]**2
        mat[1, 2] = 2.*(quat[2]*quat[3] + quat[0]*quat[1])
        mat[2, 0] = 2.*(quat[1]*quat[3] + quat[0]*quat[2])
        mat[2, 1] = 2.*(quat[2]*quat[3] + quat[0]*quat[1])
        mat[2, 2] = quat[0]**2 - quat[1]**2 - quat[2]**2 + quat[3]**2

        return np.matrix(mat)

    @staticmethod
    def mat_to_quat(mat):

        """unit quaternion [q0, q1, q2, q3] of a rotation matrix (3, 3)"""
        q0 = 0.5*np.sqrt(mat[0, 0] + mat[1, 1] + mat[2, 2])

        if q0 > CONVERSION_EPS:

            q1 = (mat[1, 2] - mat[2, 1]) / (4*q0)
            q2 = (mat[2, 0] - mat[0, 2]) / (4 * q0)
            q3 = (mat[0, 1] - mat[1, 0]) / (4 * q0)

        else:
            q0 = 0.
            q1 = np.sqrt(0.5*(mat[0, 0] + 1))
            q2 = np.sqrt(0.5*(mat[1, 1] + 1))
            q3 = np.sqrt(0.5*(mat[2, 2] + 1))

            m = np.argmax([q1, q2, q3])

            sq = [np.sign(mat[i, m]) for i in range(3)]
            sq[m] = 1

            q1, q2, q3 = q1*sq[0], q2*sq[1], q3*sq[2]

        return [q0, q1, q2, q3]

    @staticmethod
    def quat_to_euler(quat):

        """Bunge Euler angles [phi1, Phi, phi2] (radians) of a unit quaternion"""
        phi = 2.*np.arctan2(np.sqrt(quat[1]**2 + quat[2]**2), np.sqrt(quat[0]**2 + quat[3]**2))

        if phi < CONVERSION_EPS:
            phi = 0.
            phi1 = 2.*np.arctan2(quat[3], quat[0])
            phi2 = 0.

        elif np.abs(np.pi - phi) < CONVERSION_EPS:
            phi = np.pi
            phi1 = 2.*np.arctan2(quat[2], quat[0])
            phi2 = 0.

        else:
            phi1 = np.arctan2(quat[3], quat[0]) + np.arctan2(quat[2], quat[1])
            phi2 = np.arctan2(quat[3], quat[0]) - np.arctan2(quat[2], quat[1])

        return [phi1, phi, phi2]

    @staticmethod
    def euler_to_quat(euler):

        """unit quaternion [q0, q1, q2, q3] of Bunge Euler angles (radians)"""
        phi1, phi, phi2 = euler

        return [np.cos(0.5*phi)*np.cos(0.5*(phi1 + phi2)),
                np.sin(0.5*phi)*np.cos(0.5*(phi1 - phi2)),
                np.sin(0.5*phi)*np.sin(0.5*(phi1 - phi2)),
                np.cos(0.5*phi)*np.sin(0.5*(phi1 + phi2))]

    @staticmethod
    def rod_to_rtheta(rod):

        """axis-angle pair [r, theta] of a Rodrigues vector (3,)"""
        theta = 2. * np.arctan(np.linalg.norm(rod))

        if theta > CONVERSION_EPS:

            r = [rod[i]/np.tan(0.5*theta) for i in range(3)]

        else:

            r = [1, 0, 0]

        return [r, theta]

    @staticmethod
    def rtheta_to_rod(rtheta):

        """Rodrigues vector [3 floats] of [r, theta]"""
        r, theta = rtheta

        return [np.tan(0.5*theta)*r(i) for i in range(3)]

    @staticmethod
    def rod_to_mat(rod):
        """rotation matrix (3, 3) of a Rodrigues vector (3,)"""
        return Orientation.rtheta_to_mat(Orientation.rod_to_rtheta(rod))

    @staticmethod
    def mat_to_rod(mat):
        """Rodrigues vector of a rotation matrix (3, 3)"""
        return Orientation.rtheta_to_rod(Orientation.mat_to_rtheta(mat))

    def to_mat(self):
        """rotation matrix (numpy.matrix (3, 3), float32)"""
        return self.mat

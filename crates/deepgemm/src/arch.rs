/// Supported DeepGEMM GPU architecture families.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Arch {
    /// NVIDIA Hopper SM90.
    Sm90,
    /// NVIDIA Blackwell SM100.
    Sm100,
    /// NVIDIA Blackwell SM120/SM121.
    Sm120,
}

impl Arch {
    /// Returns the DeepGEMM architecture family for a CUDA compute capability.
    pub const fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
        match major {
            9 => Some(Self::Sm90),
            10 => Some(Self::Sm100),
            12 if minor == 0 || minor == 1 => Some(Self::Sm120),
            _ => None,
        }
    }

    /// Returns the canonical short architecture name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sm90 => "sm90",
            Self::Sm100 => "sm100",
            Self::Sm120 => "sm120",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm12x_compute_capability_dispatch() {
        assert_eq!(Arch::from_compute_capability(12, 0), Some(Arch::Sm120));
        assert_eq!(Arch::from_compute_capability(12, 1), Some(Arch::Sm120));
        assert_eq!(Arch::from_compute_capability(12, 2), None);
        assert_eq!(Arch::Sm120.name(), "sm120");
    }
}

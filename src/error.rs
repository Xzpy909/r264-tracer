use std::fmt;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a NAL unit could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The data ended in the middle of a syntax element.
    UnexpectedEnd,
    /// The data breaks a rule of the standard. The text names the element.
    Invalid(&'static str),
    /// The stream uses a feature this decoder does not have.
    Unsupported(&'static str),
    /// A picture or slice refers to a parameter set that has not been received.
    MissingParameterSet,
    /// The pictures are larger than
    /// [`Decoder::set_max_picture_size`](crate::Decoder::set_max_picture_size) allows.
    PictureTooLarge,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEnd => f.write_str("unexpected end of data"),
            Error::Invalid(what) => write!(f, "invalid stream: {what}"),
            Error::Unsupported(what) => write!(f, "not supported: {what}"),
            Error::MissingParameterSet => f.write_str("missing parameter set"),
            Error::PictureTooLarge => f.write_str("the picture is too large"),
        }
    }
}

impl std::error::Error for Error {}

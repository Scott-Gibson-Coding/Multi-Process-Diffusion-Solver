from mpi4py import MPI

# Main project communictaor which can connect to all available processes.
# Clone the communicator to avoid interfering with other libraries.
comm = MPI.Comm.Clone(MPI.COMM_WORLD)

# Expose MPI dtypes used in this project
MPI_BOOL = MPI.BOOL
MPI_DOUBLE = MPI.DOUBLE


def get_rank():
    """
    ## Description

    Returns the rank of the current executing thread. This should be a number from 0
    to the max number of threads minus one.

    :returns int:
        Integer representing the rank of the current thread.
    """

    return comm.Get_rank()


def send_npdata(data, dest: int, tag: int = 0, dtype=MPI_DOUBLE):
    """
    ## Description

    Wrapper function which handles sending an np array.

    :param ndarray data:
        Data to send from the current thread.
    :param int dest:
        The rank of the thread to receive the data.
    :param int, optional tag:
        Optional integer tag sent with the data.
    :param DataType dtype:
        Datatype for the data being sent.

    :returns None:
    """

    comm.Send([data, dtype], dest=dest, tag=tag)


def recv_npdata(data, source: int, tag: int = None, dtype=MPI_DOUBLE):
    """
    ## Description

    Wrapper function which handles receiving an np array. Note, that the current thread
    will block until the data is received.

    :param ndarray data:
        Data to receive from the outgoing thread.
    :param int source:
        The rank of the thread sending the data.
    :param int, optional tag:
        Optional integer tag sent with the data.
    :param DataType dtype:
        Datatype for the data being sent.

    :returns None:
    """

    recv_kwargs = {"source": source}
    if tag is not None:
        recv_kwargs["tag"] = tag

    comm.Recv([data, dtype], **recv_kwargs)

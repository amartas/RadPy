class Operator:
    """
    Base class of the operators.

    An operator reads fields from the mesh and writes fields to the mesh.
    It is a configured callable: build it one time with its constants, then
    call it with the mesh.  Operators do not import each other.  An operator
    that needs a second operator receives it as an argument and calls it as
    a function of the mesh.

    Attributes
    ----------
    reads : tuple of FieldSpec
        The fields that the operator reads.
    writes : tuple of FieldSpec
        The fields that the operator writes.
    """
    reads = ()
    writes = ()

    def Prepare(self, mesh):
        """
        Ask the field maker for the fields of the operator.  Each operator
        calls this function at the start of its call.
        """
        owner = type(self).__name__
        mesh.Require(self.reads, owner=owner, access="read")
        mesh.Require(self.writes, owner=owner, access="write")

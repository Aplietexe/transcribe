# Assumptions

1. **Operators follow documented recovery procedures.** Nobody manually
   modifies cache entries, deletes live locks or removes receipts for
   accepted submissions during normal operation.

2. **Internal code preserves the invariants of validated data.** This
   requires validation at external boundaries and controlled construction
   and mutation of internal state.

3. **External consumers depend only on documented interfaces.** No downstream
   user or fork relies on undocumented Python helpers, private implementation
   details or internal test utilities.

4. **Development environments satisfy the documented prerequisites.**
   Required tools, supported dependency versions, filesystem capabilities
   and loopback networking are available.

---- MODULE RunStoreTrace ----
EXTENDS RunStoreReentry, ObservedTraces, TLC

VARIABLES trace, position

TraceInit == Init /\ trace \in 1..Len(Traces) /\ position = 0

(* The fixture's initial Claim is setup. A Claim after a rolled-back
   registration is a response to the observed retry and consumes a row. *)
TraceNext ==
    /\ position < Len(Traces[trace])
    /\ UNCHANGED trace
    /\ \/ /\ (InternalNext \/ (ReturnClaim /\ s.exitAt = "initial"))
          /\ UNCHANGED position
       \/ /\ CallNext
          /\ ProjectCall(s') = Traces[trace][position + 1]
          /\ position' = position + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<s, trace, position>>

(* The dedicated TLC user-output file contains only complete witness IDs. *)
TraceWitness == position < Len(Traces[trace]) \/ PrintT(trace)

====

---- MODULE RunStoreReentry ----
EXTENDS Integers, Sequences, TLC

CONSTANT Mode
VARIABLE s

Call(checkpoint, kind, lock, digest, outcome, version, ref, registrations, newOwner) ==
    [checkpoint |-> checkpoint, kind |-> kind, lock |-> lock, digest |-> digest,
     outcome |-> outcome, version |-> version, ref |-> ref,
     registrations |-> registrations, newOwner |-> newOwner]

NoCall == Call("", "", "", "", "", 0, 0, 0, FALSE)

Init ==
    s = [stage |-> "idle", owner |-> 0, registrations |-> 0,
         kind |-> "none", version |-> 0, pending |-> "none",
         exitAt |-> "initial", call |-> NoCall]

(* Registering and appending stand for open SQLite transactions. The next
   actions make their writes visible atomically. A process exit drops the lock. *)
BeginRegistration(caller) ==
    /\ s.stage = "idle" /\ s.registrations = 0
    /\ s' = [s EXCEPT !.stage = "registering", !.owner = caller, !.call = NoCall]

CommitRegistration ==
    /\ s.stage = "registering"
    /\ s' = [s EXCEPT !.stage = "registered", !.registrations = 1]

ReturnClaim ==
    /\ s.stage = "registered"
    /\ s' = [s EXCEPT !.stage = "claimed",
              !.call = Call(s.exitAt, "none", "free", "same", "Claim", 0, 0, 0, TRUE)]

RecordKinds == {"running", "unknown", "recovery", "finished"}

BeginAppend(kind) ==
    /\ s.stage \in {"claimed", "ref-issued"}
    /\ s.kind \notin {"finished", "corrupt"} /\ s.version < 2
    /\ s' = [s EXCEPT !.stage = "appending", !.pending = kind, !.call = NoCall]

CommitAppend ==
    /\ s.stage = "appending"
    /\ s' = [s EXCEPT !.stage = "appended", !.kind = s.pending,
              !.version = @ + 1, !.pending = "none"]

ReadBack ==
    /\ s.stage = "appended"
    /\ s' = [s EXCEPT !.stage = "readback"]

IssueRef ==
    /\ s.stage = "readback"
    /\ s' = [s EXCEPT !.stage = "ref-issued"]

CrashPoint ==
    CASE s.stage = "registering" -> "crash-before-registration"
      [] s.stage = "registered" -> "crash-after-registration"
      [] s.stage = "appending" -> "crash-before-append"
      [] s.stage = "appended" -> "crash-after-append"
      [] s.stage = "readback" -> "crash-after-readback"
      [] s.stage = "ref-issued" -> "lost-response"
      [] OTHER -> "owner-exit"

StopOwner(checkpoint) ==
    s' = [s EXCEPT !.stage = "idle", !.exitAt = checkpoint,
          !.owner = IF s.registrations = 0 THEN 0 ELSE @,
          !.pending = "none", !.call = NoCall]

Crash == s.stage # "idle" /\ StopOwner(CrashPoint)
Release == s.stage \in {"claimed", "ref-issued"} /\ StopOwner("released")

LoseFinishedPayload ==
    /\ s.kind = "finished" /\ s.stage \in {"idle", "ref-issued"}
    /\ s' = [s EXCEPT !.kind = "corrupt", !.call = NoCall]

Checkpoint == IF s.stage = "idle" THEN s.exitAt ELSE s.stage
LockProbes == {"unknown", IF s.stage = "idle" THEN "free" ELSE "held"}

Reply(digest, lock) ==
    CASE digest = "different" -> "RequestConflict"
      [] s.kind = "corrupt" -> "RecordIntegrityError"
      [] s.kind = "finished" -> "RecordRef"
      [] Mode = "BugLockBeforeUnknown" /\ s.kind = "unknown" /\ lock = "held" ->
            "AttemptInProgress"
      [] s.kind \in {"unknown", "recovery"} -> "RecoveryRequired"
      [] lock = "held" -> "AttemptInProgress"
      [] Mode = "MutReclaimFreeLock" /\ lock = "free" -> "Claim"
      [] OTHER -> "RecoveryRequired"

Retry(caller, digest, lock) ==
    /\ s.registrations = 1 /\ caller # s.owner /\ s.stage # "appending"
    /\ LET result == Reply(digest, lock)
           ref == IF result \in {"RecordRef", "RecoveryRequired", "AttemptInProgress"}
                  THEN s.version ELSE 0
       IN s' = [s EXCEPT !.call =
                    Call(Checkpoint, s.kind, lock, digest, result, s.version, ref,
                         s.registrations, result = "Claim"),
                  !.registrations = IF result = "Claim" THEN @ + 1 ELSE @]

Next ==
    \/ \E caller \in 1..2: BeginRegistration(caller)
    \/ CommitRegistration \/ ReturnClaim
    \/ \E kind \in RecordKinds: BeginAppend(kind)
    \/ CommitAppend \/ ReadBack \/ IssueRef
    \/ Crash \/ Release \/ LoseFinishedPayload
    \/ \E caller \in 1..2, digest \in {"same", "different"}, lock \in LockProbes:
          Retry(caller, digest, lock)

Spec == Init /\ [][Next]_s

OneRegistration == s.registrations \in 0..1

CommitBeforeReturn ==
    /\ s.stage \notin {"idle", "registering"} => s.registrations = 1
    /\ s.stage \in {"appended", "readback", "ref-issued"} => s.version > 0

DigestFirst == s.call.digest = "different" =>
    s.call.outcome = "RequestConflict" /\ s.call.ref = 0

UnknownBeforeLock == s.call.digest = "same" /\ s.call.kind \in {"unknown", "recovery"} =>
    s.call.outcome = "RecoveryRequired" /\ s.call.ref = s.version

FinishedReplay == s.call.digest = "same" /\ s.call.kind = "finished" =>
    s.call.outcome = "RecordRef" /\ s.call.ref = s.version

MissingFinishedPayload == s.call.digest = "same" /\ s.call.kind = "corrupt" =>
    s.call.outcome = "RecordIntegrityError" /\ s.call.ref = 0

UnfinishedRetry == s.call.registrations = 1 /\ s.call.digest = "same"
                   /\ s.call.kind \in {"none", "running"} =>
    /\ s.call.outcome = (IF s.call.lock = "held" THEN "AttemptInProgress"
                         ELSE "RecoveryRequired")
    /\ s.call.ref = s.version

StableRetry == s.call.registrations = 1 =>
    /\ ~s.call.newOwner
    /\ s.call.version = s.version /\ s.call.registrations = s.registrations

(* The observer compares one ordered call projection: fixture checkpoint,
   pre-call facts, actual response, and post-call durable facts. *)
PrintProjection ==
    LET c == s.call IN
        Mode # "Reference" \/ c = NoCall \/
          PrintT(<<"D021", c.checkpoint, c.kind, c.lock, c.digest, c.outcome,
                   c.version, c.ref, s.version, c.registrations, s.registrations,
                   IF c.newOwner THEN "new" ELSE "same">>)

====

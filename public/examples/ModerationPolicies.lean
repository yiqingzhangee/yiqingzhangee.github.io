/- Synthetic policies from the blog. Run: lean ModerationPolicies.lean
   Inputs are evidence findings, not raw model outputs. -/
namespace Moderation

inductive Finding where
  | yes | no | unknown
  deriving DecidableEq, Repr

inductive Verdict where
  | clear | violation | review
  deriving DecidableEq, Repr

/- Either channel is sufficient. A negative needs both channels ruled out. -/
def eitherChannel (visual audio : Finding) : Finding :=
  match visual, audio with
  | .yes, _ => .yes
  | _, .yes => .yes
  | .no, .no => .no
  | _, _ => .unknown

def assess (trigger clearance : Finding) : Verdict :=
  match trigger, clearance with
  | .no, _ => .clear
  | _, .yes => .clear
  | .yes, .no => .violation
  | _, _ => .review

/- Both disclosure findings refer to qualifying evidence in the first 30 seconds.
   These sponsorship rules are evaluated only for content in scope. -/
def sponsorshipEither (sponsored visual audio : Finding) : Verdict :=
  assess sponsored (eitherChannel visual audio)

def sponsorshipSpoken (sponsored audio : Finding) : Verdict :=
  assess sponsored audio

/- Hypothetical image policy: a verified educational context is an exception
   for an image in the restricted category. Other image rules are out of scope. -/
def medicalTeachingException (restricted teaching : Finding) : Verdict :=
  assess restricted teaching

theorem sponsorshipEither_violation_iff (s v a : Finding) :
    sponsorshipEither s v a = .violation ↔
      s = .yes ∧ v = .no ∧ a = .no := by
  cases s <;> cases v <;> cases a <;> decide

theorem sponsorshipSpoken_violation_iff (s a : Finding) :
    sponsorshipSpoken s a = .violation ↔ s = .yes ∧ a = .no := by
  cases s <;> cases a <;> decide

theorem medicalTeachingException_violation_iff (r t : Finding) :
    medicalTeachingException r t = .violation ↔ r = .yes ∧ t = .no := by
  cases r <;> cases t <;> decide

theorem unconfirmedTeaching_requiresReview :
    medicalTeachingException .yes .unknown = .review := by decide

theorem uncheckedChannel_doesNotProveAbsence :
    sponsorshipEither .yes .no .unknown = .review := by decide

/- Replay the same content: the visual disclosure is verified in both cases.
   Missing audio evidence yields review. Proven absence yields a violation. -/
theorem sameEvidence_audioUnchecked :
    sponsorshipEither .yes .yes .unknown = .clear ∧
      sponsorshipSpoken .yes .unknown = .review := by decide

theorem sameEvidence_audioAbsent :
    sponsorshipEither .yes .yes .no = .clear ∧
      sponsorshipSpoken .yes .no = .violation := by decide

end Moderation

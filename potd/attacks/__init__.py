"""Section 6 attacks -- dishonest transcripts, built to be indistinguishable if we let them.

Every attack produces a transcript whose *claim* (spec, seed, dataset commitment, data order) is
some honest run's, but whose weights did not come from that claim. The truth is recorded in
`manifest["provenance"]` for our bookkeeping only: no check or verifier may read it.
"""

# Security Specification — TensorVault Firestore Rules

## Data Invariants

1. Every inference record, vector entry, and profile document lives strictly under `/users/{userId}/...` where `userId` matches `request.auth.uid`.
2. Writes require a verified email (`request.auth.token.email_verified == true`), strict key allowlists (`hasAll` + `hasOnly`), bounded string lengths and array sizes, and server timestamps (`request.time`).
3. `ownerId` and `createdAt` are immutable after creation.
4. `list` queries explicitly enforce `resource.data.ownerId == request.auth.uid` on top of the path wildcard `request.auth.uid == userId`.
5. No client may read or write another user's records, and no root catch-all grants access.

## Dirty Dozen Adversarial Payloads (all must return PERMISSION_DENIED)

1. Unauthenticated read on `/users/u1/inferences/rec1`.
2. Cross-user read: `u2` reading `/users/u1/inferences/rec1`.
3. Owner spoofing on create: `u1` creating `/users/u1/inferences/rec2` with `ownerId: "u2"`.
4. Shadow field injection: `u1` creating inference with extra key `isAdmin: true`.
5. Unverified email write: `u1` with `email_verified: false` creating a vector entry.
6. Client-forged timestamp: `u1` creating inference with `createdAt: "2020-01-01T00:00:00Z"`.
7. Invalid SHA-256 hash format: `u1` setting `imageHash: "not-a-hash"`.
8. Oversized ID poisoning: `u1` targeting doc ID of 500 characters or invalid chars (`../etc`).
9. Array bloat attack: `u1` submitting `predictions` with 50 entries or `vector` with 2048 floats.
10. Confidence out-of-bounds: `u1` writing `topConfidence: 1.5` or `-0.2`.
11. Immutable field mutation on update: `u1` changing `ownerId`, `imageHash`, or `createdAt`.
12. Cross-user list query: `u2` listing `/users/u1/vectors`.

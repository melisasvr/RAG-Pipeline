# Nimbus Security Overview

## Encryption

Files are encrypted at rest with AES-256. Data in transit is protected with TLS 1.3. Vault folders use client-side encryption, so Nimbus cannot recover a lost Vault passphrase.

## Accounts

Two-factor authentication supports authenticator apps and hardware security keys. SMS codes are not supported. Web sessions expire after 14 days of inactivity.

## Data residency

Nimbus operates data centers in Frankfurt, Virginia, and Singapore. Customers choose a data region when a workspace is created, and the data region cannot be changed after a workspace is created.

## Compliance and testing

Nimbus is certified for SOC 2 Type II and ISO 27001. Independent penetration tests are performed twice a year. Security researchers can report vulnerabilities to security@nimbus.example, and the bug bounty pays up to $5,000 per valid report.

## Retention

Deleted files stay in the trash for 30 days before permanent deletion. Audit logs are retained for 90 days on the Team plan and 12 months on the Enterprise plan.

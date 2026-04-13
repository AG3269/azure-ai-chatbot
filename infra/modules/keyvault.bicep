// ============================================================
// modules/keyvault.bicep
// Deploys Azure Key Vault with RBAC authorization.
// Soft-delete is enabled (7-day retention); purge protection
// is intentionally OFF so dev environments can be cleaned up.
// ============================================================
param baseName string
param location string
param tags object

// Unique name: kv- prefix + truncated baseName (max 24 chars total)
var vaultName = 'kv-${take(baseName, 17)}'

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: vaultName
  location: location
  tags: tags
  properties: {
    // Standard SKU covers all required features
    sku: {
      family: 'A'
      name: 'standard'
    }
    tenantId: subscription().tenantId

    // Use Azure RBAC for data-plane access instead of legacy access policies
    enableRbacAuthorization: true

    // Retain secrets for 7 days after deletion (minimum allowed)
    softDeleteRetentionInDays: 7
    enableSoftDelete: true
  }
}

// --------------- Outputs ------------------------------------
output vaultName string = keyVault.name
output vaultUri string = keyVault.properties.vaultUri

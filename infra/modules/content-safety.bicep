// ============================================================
// modules/content-safety.bicep
// Deploys Azure AI Content Safety, which provides the
// Prompt Shield feature used to detect prompt injection in
// both user messages and retrieved RAG documents.
// ============================================================
param baseName string
param location string
param keyVaultName string
param tags object

// Reference to pre-existing Key Vault
resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' existing = {
  name: keyVaultName
}

// Content Safety cognitive services account
resource contentSafetyAccount 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: 'cs-${baseName}'
  location: location
  tags: tags
  kind: 'ContentSafety' // Specialized kind for content moderation + Prompt Shield
  sku: {
    name: 'S0'
  }
  properties: {
    customSubDomainName: 'cs-${baseName}'
    publicNetworkAccess: 'enabled'
  }
}

// Store the primary key in Key Vault
resource contentSafetyKeySecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'content-safety-key'
  properties: {
    value: contentSafetyAccount.listKeys().key1
  }
}

// --------------- Outputs ------------------------------------
output endpoint string = contentSafetyAccount.properties.endpoint
output accountId string = contentSafetyAccount.id

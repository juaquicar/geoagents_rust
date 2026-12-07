//! Access rules for agents.
//!
//! An agent stores credentials of GIS databases, so being authenticated is
//! not enough:
//!
//! - It is used (seen, run, drawn) by its owner, by staff and, if it has no
//!   owner, by any user: agents without owner are the shared ones.
//! - It is modified or deleted only by its owner or by staff. An agent
//!   without owner is modified only by staff.

use crate::models::{Agent, User};

pub fn is_agent_admin(user: &User) -> bool {
    user.is_active && (user.is_staff || user.is_superuser)
}

pub fn can_use_agent(user: &User, agent: &Agent) -> bool {
    is_agent_admin(user) || agent.owner_id.is_none() || agent.owner_id == Some(user.id)
}

pub fn can_manage_agent(user: &User, agent: &Agent) -> bool {
    is_agent_admin(user) || agent.owner_id == Some(user.id)
}

/// SQL condition (over the `agents` table, with the given alias) for the
/// agents a user can see. Returns the fragment; bind the user id as `$n`.
pub fn visible_agents_sql(user: &User, alias: &str, param: usize) -> String {
    if is_agent_admin(user) {
        "TRUE".to_string()
    } else {
        format!("({alias}.owner_id = ${param} OR {alias}.owner_id IS NULL)")
    }
}

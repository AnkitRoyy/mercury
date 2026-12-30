uint8 LEFT=0
uint8 RIGHT=1

uint8 OBSERVED=0
uint8 EXTRAPOLATED=1
uint8 COASTED=2

uint32 id
uint8 side
uint8 source
geometry_msgs/Point start
geometry_msgs/Point end
float32 confidence
float32 existence_prob
float32 log_odds
float32 sigma_m
float32 distance_since_seen_m
builtin_interfaces/Time last_seen
float32 influence_now
float32 influence_future
float32 keep_value
